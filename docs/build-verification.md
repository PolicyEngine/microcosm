# Build verification

`microcosm-verify-release-build` writes a build's verification into its
release folder. It verifies builds of six releases:
`microcosm-us-2024-national`, `microcosm-us-2024-local`,
`microcosm-uk-2024-25-national`, `microcosm-uk-2024-25-dense`,
`microcosm-be-2025-national` and `microcosm-be-2026-national`. It also
verifies a source-enrichment build (`release_type` `source_enrichment`) of
`microcosm-us-2024-national` or `microcosm-us-2024-receipt-donor`, only with
its promotion group skipped ([Source-enrichment
builds](#source-enrichment-builds)). Every other release is refused.

```bash
uv run microcosm-verify-release-build <release folder> \
  --artifact-root <artifacts directory> \
  --part-results <part file> --part-results <part file> ...
```

## What it reads

- The folder's `release_manifest.json`, which names the release, the build
  and the repository, and lists the build's data files with their SHA-256.
- The folder's `build_manifest.json`: `code.git_commit`, the commit the
  build was made at, and `code.check_parts`, each part the build's checks
  ran in with its `run.policy_sha256`.
- One `--part-results` file for each part `code.check_parts` lists, as the
  build tool wrote it. Parts from another run (the US `base`, `pool` and
  `release_check_preflight`, the UK `spine`) are copied when given and not
  required.
- From the Hub, the files of the release's current build that its
  comparison reads, by their paths in that build's folder
  (`build_verification.CURRENT_BUILD_FILES`), with the Hugging Face
  credential the machine has. The UK release repository is private, so a UK
  verification needs a token that can read it. A BE release has no entry in
  the dataset registry, so its current build is the one named by
  `releases.json` in the repository BE's release contract names
  (`hf.artifact_repo`). `releases.json` is read
  into a cache folder of the command's own, which starts empty, so a copy
  an earlier read left in the Hugging Face cache, which may name a build
  that is no longer current, is never used.

It refuses, writing nothing (exit 2), a folder whose part files are of
another country, give a part twice, hold a promotion part, hold an
unfinished part, hold a part that the build manifest doesn't list and that
isn't a part from another run (`build_verification.OTHER_RUN_PARTS`), record
another entry-policy digest than the build manifest records for the part, or
leave out a listed part. The digest shows that a listed part ran under this
build's check entries; part files record no build ID, so the digest can't
tell this build's part from another build's at the same check-file
version. It also refuses a
data file whose bytes differ from the release manifest, and a report larger
than 4 MiB (`VERIFICATION_REPORT_MAX_BYTES`), the most the telemetry
collector accepts.

## The promotion part

The command runs the release's promotion part: `national_promotion` for the
national releases, `local_promotion` for the local-area releases. Its
stages, in order:

1. `<part>.provenance`
   - `<country>_<scope>_build_commit_on_main` fetches `main` from `origin`
     into `refs/remotes/origin/main` in the checkout the command runs from,
     and fails when the build's commit is not in that reference's history.
     A fetch that fails leaves the entry without evidence, which blocks.
   - `<country>_national_reference_is_current_build` (national releases)
     fails when the build's `release_certification.json` records the
     comparison selection `pinned`: certification compared the build with a
     build that `--reference-build` named. Such a build is never promoted. A
     folder without the record leaves the entry without evidence, which
     blocks. BE declares no such entry: its builds have no certification
     record.
2. `<part>.current_build` compares the build with the release's current
   build (`current_build_comparison`). When the release has no current
   build, or its files can't be read, the entry has no evidence, which
   blocks, and the reason names the file, the error and the error it was
   raised from, with the query strings of web addresses left out (a signed
   storage address carries its signature there). The outcome's
   details name the current build it compared with (`current_build`).
   So a release's first build, which has no current build to compare with,
   always fails its promotion part: only a forced promotion
   (`microcosm-promote-release-build --forced-reason`) can make it current.
   So does a BE build compared with a current build whose
   `calibration_diagnostics.json` is not schema 9, as both BE releases'
   builds of August 2026 are: their rows can't be compared, and the reason
   names the schema version.

The run's conditions (the US exact-k arm's `exact_k_arm`) come from the
build parts' own runs. It is a release candidate when
`report_release_candidate` says the build's parts are.

## Source-enrichment builds

A source-enrichment build's one part is `source_enrichment`, which the
enrichment tools run (`tools/build_us_spm_role_enrichment.py`,
`tools/build_us_receipt_enrichment_release.py`). The command verifies such a
build only with `--checks promotion=skip` and refuses it, writing nothing
(exit 2), with any other promotion mode: it runs no promotion part, and the
report's promotion group is skipped, with no entries, so the report's verdict
is `failed` and its build group decides the upload. The build is a release
candidate when part `source_enrichment` says so
(`release_candidacy_part(release, release_type)`). The upload and promotion
treat the build as they did before it was verified: the upload never makes
it current, and a person promotes it.

## BE builds

`tools/assemble_spec_release_dir.py` runs this command on each folder it
assembles, with the build's two part files. `build` holds the checks that
the build's check node evaluated and stored (`gates.battery@1`), so it isn't
a release candidate's part, and `national_release` holds
`be_national_source_coverage`, which runs as the folder is assembled;
`national_release` decides whether the build is a release candidate. The
promotion part compares every calibrated target of the two builds, each with
the same weight, and caps each target's error at 10, as BE's calibration
does.

## `--checks`

`enforce`, `report` or `skip` sets both groups; `build=<mode>` and
`promotion=<mode>` set one each. The build group's mode is the least strict
mode its parts ran in, and a `build=` value that differs is refused. With no
value the promotion part enforces. A skipped promotion part reads no
current build and fails its group.

## What it writes

- `check_results.json`: the build parts as their files recorded them, in
  `code.check_parts` order, then the parts from another run, then the
  promotion part.
- `verification_report.json`: the release, build and country; the build's
  commit and the verifying checkout's commit; the time; whether the build is
  a release candidate and which parts are reduced; for each group (`build`,
  `promotion`) its mode, verdict, number of entries, the entries that block
  and the entries waived; the SHA-256 of `check_results.json` and of every
  other file the release manifest lists.
- `release_manifest.json` lists both files (roles `check_results` and
  `verification_report`, kind `diagnostics`). When the folder has a
  `sha256sums.txt`, it gets both files' lines and the manifest's new digest.

It exits 0 when the report passes and 1 when it fails; both files are
written either way, so a failed build can still be staged. Every file is
first written to a temporary file in the folder and moved into place only
once all of them are written, so a refusal or an error (exit 2) leaves the
folder as it was.
