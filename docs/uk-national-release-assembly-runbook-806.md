# UK national release assembly runbook (#806)

This runbook turns a green UK national calibration candidate into a
published build of the national release, `microcosm-uk-2024-25-national`,
and then, after review, makes it the release's current build. Each build is
published once into its own folder,
`releases/microcosm-uk-2024-25-national/<build>/`, through the emitter, and
the repository's `releases.json` records which build is current. The build is
the calibration attempt id; nothing is tagged.

Do not run this sequence in PR CI. Calibration, certification, assembly, and
publication consume licensed data and operator credentials.

`tools/run_uk_cut.py all` runs this whole sequence by itself and ends every
run in verification, staging and upload, making the build current when its
verification report allows (tracker task 3.1 · 6; see
[the national build runbook](national-build-runbook.md#building-a-uk-national-build)).
It checks before any step that the token can write the UK release and
staging repositories. This runbook is the same sequence step by step, for a
build assembled or uploaded by hand.

## Prerequisites

Before starting, export:

- `HF_TOKEN` (or `HUGGINGFACE_TOKEN`, or a token saved by `hf auth login`),
  with write access to `policyengine/populace-uk-private`. The publication
  command starts the separately installed `microcosm-emitter` (0.25.0 or
  later) as its child process, and the emitter uses the token it inherits,
  for the release commit and for submitting the build's calibration
  diagnostics to the collector.

The token comes from your shell. No step needs a signing key: the gate
reports and the certification carry no signature, and are tied to the build
by the SHA-256 digests the certification and the release manifest record
(see [3. Assemble the release directory](#3-assemble-the-release-directory)).

The publication command sends no Slack alert. The calibration diagnostics
dashboard announces new and current builds, comparing `releases.json` before
and after each change.

Keep the spine H5, its sibling `.build.json`, `.spine_gates.json` and
`.spine.check_results.json` (the part file of its own checks, which the
`.build.json` binds), the
Ledger consumer artifact and manifest digest, and the cut's reference
directory together through the run.

## 0. Resolve the reference

The cut compares with the current build of the national line, as
`releases.json` in `policyengine/populace-uk-private` names it
(microcosm#1095). Resolve it once, into a directory the run keeps:

```bash
uv run --no-sync python tools/resolve_uk_reference.py \
  --release microcosm-uk-2024-25-national --output-dir <reference-dir>
```

This refuses a build that is withdrawn or not certified shippable, and
writes the dataset, `reference.json` (its record), `input_mass_reference.json`
(its input-mass totals and carriers, licensed-data aggregates that stay with
the run) and `reference_surface.json` (the columns it exports and the inputs
it carries, names and flags only). `tools/run_uk_cut.py` does this itself as
its `reference` step.

## 1. Calibrate the national candidate

Use the UK build driver's national release role (`microcosm-build-uk`,
`tools/build_uk_full.py`; `tools/build_uk_rowwise_candidate.py` is a stub
over the same driver, and the role dispatches to the retained calibration
seam) and record the input digest rather than relying on a mutable path:

```bash
uv run --no-sync python tools/build_uk_full.py --release-role national \
  --input-h5 <spine-h5> \
  --input-sha256 <spine-h5-sha256> \
  --ledger-facts <ledger-consumer-facts> \
  --ledger-facts-sha256 <ledger-facts-sha256> \
  --ledger-manifest-sha256 <ledger-manifest-sha256> \
  --reference-h5 <reference-dir>/microcosm_uk_2024_25.h5 \
  --reference-record <reference-dir>/reference.json \
  --out <candidate-dir>
```

The national role builds only on a geography-first spine of one geographic
clone whose households carry their areas. It refuses every build until the
degenerate-surface register's `household.atomic_area_basis` exclusion applies
on the national line and is in force on the build's review date
(microcosm#931). The [UK full-build graph](uk-full-build-graph.md#the-national-role)
describes the refusals.

`--reference-h5` with `--reference-record` makes the build compare the
finished candidate with the reference after the bundle is staged:
`score_vs_reference.json` lands in `<candidate-dir>/build/`. It is a report
with no verdict: each side's loss on the targets both can materialize and how many
targets each fits more closely, with `no_threshold_applied`. Rows the
reference cannot materialize are pruned from both arms and named on stderr;
a pruned measure needs an entry for this reference in
`uk/reference_unresolvable_measures.json`. The receipt rides the staging
telemetry as `artifacts/score_vs_reference.json`, and the manifest records
`evaluation` (`status`, `reference`, `losses`, `targets`, `scored_surface`,
`pruned_measures`). The comparison never blocks the build: an error is
recorded as `status: error` and warned. Without the flags the manifest says
`not_requested`, and the certifier has no receipt to read until the candidate
is scored with `tools/score_uk_national_candidate.py`, given `--reference-h5`
and `--reference-record`.

The role's doctrine is the campaign posture (1,500 epochs, `loss_family_equal`,
learning rate 0.02, seed 0): a certified cut passes no solve flags and records
no overrides. `<candidate-dir>` gets the US builder's layout:
`build_record.json` at its top, `microcosm_uk_2024_25.h5` in `artifacts/`,
and `calibration_diagnostics.json`,
`microcosm_uk_2024_25.terminal_gates.json`, `national_target_registry.json`,
`national_contract_registry.json` (the full compiled register the scoring
surface takes its band edges from), `rowwise_candidate_manifest.json` and
every other file the build writes in `build/`. The build
record's id has the form
`uk-frs-calibration-attempt-<YYYYMMDDTHHMMSSZ>-<uuid8>`; it is the build's
name in both release manifests and in its folder on the Hub.

## 2. Score and certify the cut

The score receipt is the build's own when the national role was given
`--reference-h5` (`<candidate-dir>/build/score_vs_reference.json`); otherwise
create it with `tools/score_uk_national_candidate.py`, given `--reference-h5
<reference-dir>/microcosm_uk_2024_25.h5`, `--reference-record
<reference-dir>/reference.json` and `--output-json
<candidate-dir>/build/score_vs_reference.json`. The certifier reads no
verdict from it: it refuses a receipt that names another candidate or another reference than the
cut's, whose scored surface does not close over its pruned rows, or which
carries no evaluation block.

Next, score the reform validation: the candidate simulated in the pinned
policyengine-uk under current law and under each of HMRC's ready-reckoner
changes in `uk/hmrc_ready_reckoner_reforms.json`, with each simulated budget
effect written beside HMRC's figure for 2026-27. The command writes nothing
unless every configured change has a finite effect, and no difference from
HMRC's figure refuses the build. It loads the national file once and scores
each reform on a copy of the current-law simulation, holding up to three
copies of the file's arrays at once:

```bash
uv run --no-sync python tools/validate_uk_reforms.py \
  --candidate-h5 <candidate-dir>/artifacts/microcosm_uk_2024_25.h5 \
  --candidate-sha256 <candidate-sha256-from-build-record> \
  --release-id microcosm-uk-2024-25-national \
  --output-json <candidate-dir>/build/reform_validation.json
```

Then certify the build. The certification refuses, before any check runs, a
reform validation that is missing, was scored on another file, names another
release, or lacks a configured change or a finite effect; its record names
the file and its digest:

```bash
uv run --no-sync python tools/certify_build.py <candidate-dir>
```

The command takes every input from the folder `tools/run_uk_cut.py` builds
in, `<work dir>/cuts/<label>-<commit>/`, which must be `<candidate-dir>`, and
from `<work dir>/inputs/`: the dataset and its digest (`build_record.json`),
the spine and its digest (`spine/`), the build's reports and the reform
validation (`build/`), the reference (`reference/`), the Chronicle facts and their pins
(`inputs/chronicle_uk/`) and the conditioned supports
(`inputs/atomic_area_supports/`). It certifies the build and then, if every
part passed, assembles the release directory (§3).

A build whose progress uploads never reached the staging repository (its
`build_record.json` `staging_delivery`) needs `--allow-missing-staging`:

```bash
uv run --no-sync python tools/certify_build.py <candidate-dir> --allow-missing-staging
```

Without it, the command refuses such a build before it certifies anything,
since the assembly's build checks would refuse it. With it, the command gives
the option to the certification, whose record lists it in `overrides`, and to
the assembly, whose build checks list it in the build manifest's
`build_checks` record.

The conditioned atomic-area supports are the three the spine was built on,
which the spine took as `--atomic-support-*` (microcosm#931). Before any gate runs, the certifier holds each to
`sources.yaml`'s conditioned register. It then recomputes the spine's area
definition from them, and refuses a spine sidecar whose `definition_sha256`
is another. It also refuses a sidecar whose `resource_pins` or
`stage_artifact_pins` are not the checkout's package's for the stages the
spine ran, as for a spine built at another commit whose resources have
changed since. Each refusal names the field, the stage, the resource or the
artifact.

The input-mass, export-surface and input-coverage gates compare the candidate
with the reference: its totals within the relative tolerance `uk/checks.json`
declares, no column losing more than its declared share of the reference's
total (`maximum_relative_drop`), and each line's reviewed exclusions keyed
`<release>@<build>`; its exported columns (a column only the candidate
exports must be a declared extra, an entry the reference now carries is
reported as redundant), and the inputs it carries (each must reach the
candidate's export with signal, less the coverage manifest's reviewed
exclusions). The certifier refuses an input-mass reference or a surface that
names another build than the reference record (`reference/reference.json`),
and the certification records the reference in its `comparison.reference`
block.

The spine is stage evidence for the family build-state gates, so the spine's digest must be the parent the calibration recorded (`build_record.input_posture.sha256`, `source_pins.input_h5.sha256`, the diagnostics' `build.input_posture`); a spine that pins correctly but is not that parent is refused before any gate runs, and the certification records it as `parent_spine`.

The certifier also requires the spine's build sidecar to be the one the build
record names. Before it checks its commits or reads the Ledger, it runs its own
checks, stage `national_release.final` of `uk/checks.json`: that sidecar's
geography binding at one clone, with the helper the dense pre-flight uses
(`uk_national_household_base_geography`), its resource and stage artifact pins
(`uk_national_household_base_package`), the complete reform validation
(`uk_national_reform_validation_complete`), no clone index in the candidate
(`uk_national_no_clone_index`, microcosm#931) and the score receipt
(`uk_national_score_receipt`). A failing entry stops the certifier there.

This writes `microcosm_uk_2024_25.release_cut_gates.json` and
`microcosm_uk_2024_25.release_certification.json` in `<candidate-dir>/build/`,
beside the part files of its checks,
`microcosm_uk_2024_25.national_release.check_results.json` and
`microcosm_uk_2024_25.national.check_results.json`,
where the build record's `certification.expected_artifact` names the record
(kind `microcosm_release_certification`). A build that any check refuses
gets no record and no release directory: the certifier writes the attempt's
failed Logbook row and an error report, and the command exits with the
refusal.

**Interim check until microcosm#1276 lands.** microcosm#1281 removed the QRF
tail-concentration gate, and nothing release-blocking yet checks the SPI
stage-1 columns (`hmrc_spi_*` and the other stage-1 outputs). Before
publication, measure the candidate and the reference (the currently promoted cut)
together:

```bash
uv run --no-sync python tools/measure_uk_weighted_integrity_baselines.py \
  --h5 candidate=<candidate-dir>/artifacts/microcosm_uk_2024_25.h5 \
  --h5 previous=<reference-dir>/microcosm_uk_2024_25.h5 \
  --output <candidate-dir>/build/stage1_comparison.json
```

Compare each stage-1 column's weighted total (`input_mass_totals`) and carrier
count (`qrf_tail`) between the two, and explain any column that moves by more
than half in either direction before continuing. microcosm#1256 cut
`hmrc_spi_incapacity_benefit_income` by about six-sevenths, and only this kind
of comparison would have shown it. The file is licensed output: keep it
local, out of the release directory and out of any public text. The tool
suppresses carrier counts below 10.

## 3. Assemble the release directory

`tools/certify_build.py` assembles the release directory once the build is
certified, with `tools/assemble_uk_release_dir.py`. Assembly verifies the
complete hash join before writing, mints the calibration NPZ from the
candidate and spine weights, copies the certified evidence byte-for-byte,
and validates the finished directory. It refuses a record that does not
certify the build, or that names another build or another build commit than
the diagnostics record, and refuses to be given other overrides than the
record's `overrides`, so the build manifest's `build_checks` record lists the
same. To assemble a certified build again by hand, adding
`--allow-missing-staging` if the record lists it:

```bash
uv run --no-sync python tools/assemble_uk_release_dir.py \
  --candidate-h5 <candidate-dir>/artifacts/microcosm_uk_2024_25.h5 \
  --spine-h5 <spine-h5> \
  --certification-json <candidate-dir>/build/microcosm_uk_2024_25.release_certification.json \
  --build-record-json <candidate-dir>/build_record.json \
  --diagnostics-json <candidate-dir>/build/calibration_diagnostics.json \
  --seam-gate-report <candidate-dir>/build/microcosm_uk_2024_25.terminal_gates.json \
  --release-cut-gate-json <candidate-dir>/build/microcosm_uk_2024_25.release_cut_gates.json \
  --score-receipt <candidate-dir>/build/score_vs_reference.json \
  --reform-validation-json <candidate-dir>/build/reform_validation.json \
  --candidate-manifest-json <candidate-dir>/build/rowwise_candidate_manifest.json \
  --out-dir <candidate-dir>/releases
```

The output is
`<candidate-dir>/releases/microcosm-uk-2024-25-national/`, and the
calibration NPZ lands beside the candidate, in `<candidate-dir>/artifacts/`.
Both manifests name the release and the build (`release` and `build`), the release manifest records
`built_at`, `built_with_model_package` and `built_with_core_package` at its
top level and each file's `role` (`dataset`, `calibration_weights`,
`calibration_diagnostics`, each evidence file's key, and for the build's
Orrery inputs, which the release folder holds too, `orrery_schema`,
`execution_overlay` and `orrery_upstream`), and no artifact pins a revision.
[UK graph inputs](orrery-publication.md) says how they reach the collector. The JSON summary records every digest, the release and the
build, and the exact publication and promotion commands.

The release manifest lists `release_certification.json`, `spine_gates.json`,
`terminal_gates.json`, `release_cut_gates.json`, `score_vs_reference.json` and
`reform_validation.json` with their SHA-256 digests. Validation refuses a manifest that omits one, a
file whose bytes differ from the digest the manifest lists or the
certification records for it (`checks.<name>.sha256`,
`comparison.report.sha256`, `reform_validation.sha256`), and a certification whose `dataset.sha256`
or `dataset.filename` differs from the SHA-256 or the path the manifest
records for the national dataset (`default_datasets.national`). A
candidate certified before signatures were removed (certification schema 2)
fails this validation and must be built again.

Assembly stages into a private directory, runs the build checks there
(`microcosm.data.build_checks`: a run whose progress uploads never reached the
staging repository is refused unless `--allow-missing-staging` is given, then
the release contract runs, and the build manifest records that they did, with
the override if given), and atomically renames into empty destinations: re-assembling a cut requires removing the
previous `<candidate-dir>/releases/microcosm-uk-2024-25-national/`
directory and the previously minted calibration NPZ first.
`tools/certify_build.py` refuses a build whose release directory or
calibration NPZ exists before it certifies anything. Because one command
certifies and assembles, an assembly refusal makes the next run repeat the
whole UK certification, which adds another certification row to the
Logbook. Release identity — the attempt id,
spine digest, and every runtime pin — comes only from the diagnostics
build block; `--runtime-version PACKAGE=VERSION` may re-assert a recorded value
as an operator cross-check but refuses to replace one.

## 4. Publish for inspection

Run the assembler's `publish_command` first. Its shape is:

```bash
uv run microcosm-publish-release-build \
  <candidate-dir>/releases/microcosm-uk-2024-25-national \
  --repo-id policyengine/populace-uk-private \
  --artifact-root <candidate-dir>/artifacts
```

It refuses at once, before it starts an emitter, when `HF_HUB_OFFLINE` or
`TRANSFORMERS_OFFLINE` is set, since the emitter inherits them and could not
reach the Hub. It checks the build against the release contract again
(the data checks it leaves to a build that recorded its own are all US or
local-area checks, so a UK national build gets its whole contract), starts
the emitter, and hands nothing over unless the emitter's write-access check
finds a credential that can write the repository. It then hands every
file to the emitter with its role and SHA-256. The emitter writes the build's
folder and `releases.json` in one commit, listing the build. The build's
verification report decides whether that commit also makes it current
([automatic promotion](automatic-promotion.md)): it does when the report
passed, lists no waived outcome and compared the build with the release's
current build, which `releases.json` still names; otherwise the build is
listed without becoming current, and the printed `not_current_reason` says
why. Upload refuses a folder without a report, one whose files changed since
the verification, and one whose build checks failed. The command waits for the emitter's answer and prints its
receipt: `status` is `published`, `pending` (the emitter is still trying, and
keeps the change queued for an hour), `refused` with an `error_code`, or
`unavailable` (no emitter answered).
Running the same command again is safe: a build already published with the
same release manifest is reported `published`, and one published with a
different manifest is refused (`BUILD_FOLDER_EXISTS`), since a build is never
changed after publishing. `--preflight-only` runs the checks and starts no
emitter.

The assembler also prints this `promote_command`; keep it for §6 and run it,
for a build that upload did not make current, only after the build passes the
review in §5:

```bash
uv run microcosm-publish-release-build \
  <candidate-dir>/releases/microcosm-uk-2024-25-national \
  --repo-id policyengine/populace-uk-private \
  --promote
```

## 5. Inspect on the dashboard

Open the calibration-diagnostics dashboard with:

```text
?country=uk&release=microcosm-uk-2024-25-national
```

Adjudicate the release using the copied certification, scoped gate reports,
calibration diagnostics, and score receipt. The release remains inspect-only
until that review is complete.

The dashboard shows a build published into its own folder only once it reads
`releases.json`; until then, review the assembled directory's files.

## 6. Make the reviewed build current

A build that upload made current (§4) needs no promotion. For one it did not,
after completing the review in §5, run the assembler's `promote_command`
shown in §4. Its verification report decides again: the promotion is refused
unless the report passed, lists no waived outcome and compared the build with
the release's current build, or `--forced-reason "<why>"` is added, which
never passes failed build checks
([automatic promotion](automatic-promotion.md#forced-promotion)). The emitter sets the national release's `current` in `releases.json`
to this build. The command succeeds only when the receipt is `published` and
names this build as `current`.

The emitter refuses every change to a release's current build while any
`latest*.json` pointer file is in the repository (`POINTER_FILES_PRESENT`),
so that pointer files and `releases.json` cannot disagree. The repository's
switch to `releases.json` deleted them and nothing writes them, so the
command refuses, before it starts an emitter, only if one has appeared
again: remove it, then run the command again.

The 2025 national release is the default UK load (microcosm#823):
`microcosm.data.load("uk")` and `microcosm.data.load("uk", 2025)` read its
current build from `releases.json`, and `load(..., build=<build>)` loads a
listed build instead. An explicit `microcosm.data.load("uk", 2023)` reads
the current build of release `populace-uk-2023`, the June 2023 build that the
switch moved there from `latest.json`.
