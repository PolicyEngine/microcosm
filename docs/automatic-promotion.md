# Upload and promotion decided by the verification report

For a release whose builds are verified, `microcosm-publish-release-build`
and `microcosm-promote-release-build` read the build's verification report
(`verification_report.json`) and its check results (`check_results.json`),
which `microcosm-verify-release-build` writes into the build folder and lists
in its `release_manifest.json`. The report decides whether the build is
uploaded, and whether it becomes its release's current build. A release's
builds are verified when `microcosm.build.build_verification.release_is_verified`
says so for its folder: the US national and local-area releases, the UK
national and dense releases and BE's two national releases (`microcosm-us-2024-national`, `microcosm-us-2024-local`, `microcosm-uk-2024-25-national`, `microcosm-uk-2024-25-dense`, `microcosm-be-2025-national` and `microcosm-be-2026-national`), without their source-enrichment builds; the UK `local-k<N>`
releases are not verified. Every other release is uploaded and
promoted as [the release contract](release-contract.md#promotion) describes.

A source-enrichment build of `microcosm-us-2024-national` or
`microcosm-us-2024-receipt-donor` is verified too: its tool runs part
`source_enrichment`, verifies the certified folder with `--checks
promotion=skip`, stages it and uploads it when the report's build group
passed. Its report does not decide its upload or promotion as the rules
below describe, since `release_is_verified` is false for a source-enrichment
build: the tools upload it without `--make-current`, and a
person makes it current, with `microcosm-promote-release-build --forced-reason
"<why>"`, which records the reason with the promotion, or
`microcosm-publish-release-build --promote`
([the native SPM role runbook](us-native-spm-role-source-enrichment.md),
[the reported-receipt runbook](us-reported-receipt-source-enrichment.md)).

The code is in `microcosm.build.release_publication`: `verified_build` reads
and checks a local folder's report, `publish_release_build` applies the
upload's rules and `promote_build` the promotion's.

## What upload requires

Before the release contract runs, the command refuses the folder, and hands
nothing over, unless all of these hold:

1. `release_manifest.json` lists `verification_report.json` (role
   `verification_report`) and `check_results.json` (role `check_results`),
   one of each. A folder without them has not been verified: run
   `microcosm-verify-release-build` on it first.
2. Every file the release manifest lists matches its SHA-256 there, read from
   the folder or from `--artifact-root`.
3. The report names the folder's release and build, records the SHA-256 of
   `check_results.json`, and records in its `data_files`, with the SHA-256
   the file has now, every file the release manifest lists other than the
   report and `check_results.json`. A change to one of them, or to
   `check_results.json`, after the verification (an H5 replaced, check
   results written again) is refused with its name: verify the build again.
   `build_manifest.json` is not among them, because the release manifest
   doesn't list it, so this rule doesn't refuse a change to it.
4. The report is a release candidate's (`release_candidate: true`): no part
   ran on a reduced build.
5. The report's build group passed. A build group that failed (some entry
   blocks) or was skipped is never uploaded.
6. A `*_current_build_comparison` outcome that passed names the build it was
   compared with in `details.current_build`. One that doesn't is refused,
   at upload and at promotion, with a reason or without, rather than read
   as a comparison with no current build: verify the build again. So is a
   promotion part whose mode isn't `skip` but whose `<part>.current_build`
   stage records no such outcome, or one marked `not_applicable`.
7. The report says what `check_results.json` records. Its promotion group
   covers the release's promotion part (`national_promotion` or
   `local_promotion`) and its build group every other part. Each group needs
   a part, and every part must have finished. Each group's mode must be the
   least strict of its parts' modes, and its blocking and waived entries
   those the parts record. `release_candidate` must be what the parts give
   (`report_release_candidate`). A report that differs is refused, at upload
   and at promotion, with a reason or without, naming each difference:
   verify the build again.

## When upload makes the build current

The upload makes the build current in the same change, one commit to
`releases.json` (`PublishRelease` with `make_current`), exactly when:

- the report's verdict is `passed`: the promotion group passed too;
- neither group lists a waived outcome;
- a national build's `release_certification.json` doesn't record a
  comparison with another build than the current one (below); and
- the release's current build, read from `releases.json` after the
  simulation and just before the hand-over, is the one the report's
  promotion part compared the build with: the `details.current_build` of the
  `*_current_build_comparison` outcome in the `<part>.current_build` stage of
  `national_promotion` or `local_promotion`. A comparison that found no
  current build to compare with is recorded as `evidence_absent` and blocks
  the promotion group, so a release's first verified build is uploaded
  without becoming current, and is made current with a forced promotion.

Otherwise the build is uploaded without becoming current. The printed JSON's
`not_current_reason` says which rule kept it, and the explanation on stderr
repeats it; neither makes the command fail. A `releases.json` that cannot be
read also keeps the build from becoming current, because its current build
is not known. A build that is current already, because an earlier upload of
it that was pending or expired landed later or a forced promotion made it
current, stays current when the upload is run again, and the output gives no
`not_current_reason`. A `--make-current` refused while `releases.json` cannot
be read uploads nothing: run the command again once it can be read.

Once an upload that made its build current has landed, the command runs the
check a promotion runs (`_check_promotion`: `microcosm.data.load` returns the
build) after comparing the Hub's SHA-256 values with the uploaded files. The
outcome's `check_after_hand_over` is the first of the two that failed, or the
second with both details.

`--make-current` is not needed for these releases. Given for a build whose
report keeps it from becoming current, the command refuses and hands nothing
over: before the simulation when a group did not pass or an outcome was
waived, and after it when the release's current build has changed. Nothing
is uploaded then: upload it without `--make-current`, then use a forced
promotion (below) if it should still become current.

## Promotion

`microcosm-promote-release-build <repository> <release> <build>` downloads
the build's `verification_report.json` and `check_results.json` from its
folder when its release manifest lists them, checks each against the release
manifest's SHA-256, and checks the report against the check results and the
release manifest's other files as upload does. The promotion names the
report by its SHA-256 (`PromoteBuild.verification_report_sha256`).

Without `--forced-reason`, the command promotes only a build whose report
passed, lists no waived outcome, and compared the build with the current
build `releases.json` names. It checks the report before it downloads the
dataset files, and reads `releases.json` again after the simulation, just
before the hand-over, so a build made current in the meantime also stops
it. It refuses:

- a build without a report;
- a report that is not a release candidate's (`release_candidate: false`),
  which a build uploaded before these rules may have;
- a report whose build or promotion group failed or was skipped;
- a report that lists a waived outcome;
- a build compared with another current build, with the message
  `build <build> was compared with <compared>, but the current build of
  <release> is now <current>; verify it again, or give --forced-reason`.

The build `releases.json` names as current already passes the last rule
without a reason, whatever build its report compared it with, and every other
rule still applies to it. Promoting it again changes nothing on the Hub (the
emitter finds `releases.json` unchanged) and sends its `releases-record` to
the collector again, so a person can resend the record of a build whose
submission the collector didn't accept, such as one a UK run on Modal made
current. Run it with the Hugging Face account that made the build current:
the collector refuses a copy another account sends.

Making an older build current again is a promotion like any other, so its
report, which compared it with the build that was current then, usually needs
`--forced-reason`; the advice printed after a failed check names it.
`microcosm-publish-release-build <release folder> --promote` takes
`--forced-reason` too, and refuses it without `--promote`.

## The current build each change expects

The emitter writes the commit after the hand-over, up to an hour later
while the Hub is unavailable, so the current build can change after the
command last read `releases.json`. Every `PublishRelease` and `PromoteBuild`
the two commands send therefore names the current build they read just
before the hand-over (`expected_current_build`, `None` when the release has
none), for every release and with or without `--forced-reason`. The emitter
compares it with `releases.json` at the parent of its commit, on every
attempt:

- a promotion is refused with `CURRENT_BUILD_CHANGED`, and the command
  prints the emitter's message, which names the build now current, and says
  to verify the build again against it and promote it then (for a forced
  promotion, or a release whose builds are not verified, to run the command
  again);
- an upload that was to make its build current publishes the build and
  leaves `current` as it is; for a verified build, `not_current_reason`
  names the build now current and says to verify the build again, then make
  it current with `microcosm-promote-release-build`;
- a promotion of the build that is already current is found unchanged.

An upload that doesn't make its build current reads no current build and
names none.

## The emitter these commands need

Upload, promotion, withdrawal and staging start the `microcosm-emitter`
installed on the machine, and refuse one older than 0.25.0, naming the
command that upgrades it:

```bash
uv tool install --upgrade 'microcosm-emitter>=0.25.0'
```

Each builder upgrades their own machine with it, once. 0.25.0 is the first
release that makes the comparison above; an earlier one ignores
`expected_current_build`. It is also the first that sends the collector the
build's `verification_report.json` and, with `releases.json`, what each change
to the current build was: the kind of change, the build current before it,
the report's SHA-256 and any forced reason.

## Forced promotion

```bash
uv run microcosm-promote-release-build <repository> <release> <build> \
  --forced-reason "<why the build should be current>"
```

The reason must be one line of text, not blank, at most 500 characters, with
no control characters (`check_forced_reason` in
`microcosm_emitter_interface.verification_reports`); the command checks it
before anything else and sends it with the promotion
(`PromoteBuild.forced_reason`). The emitter writes it, with the report's path
and SHA-256, into the description of the release commit on the Hugging Face
Hub, which anyone who can read the repository sees. A reason makes current a build without a
report, a build whose report is not a release candidate's, a build whose
promotion group failed or was skipped, a build with a waived outcome, and a
build compared with another current build. No reason makes current:

- a build whose build group failed or was skipped; or
- a national build that certification compared with a build pinned with
  `--reference-build` instead of the release's current build (Anthony,
  2026-12-09). Its `<country>_national_reference_is_current_build` outcome
  failed, or its `release_certification.json` records a
  `comparison.reference.selection` other than `current`. The record is read
  as well because promotion checks that were skipped record no outcome. A
  promotion downloads it when the release manifest lists it, and checks its
  SHA-256. A build without a report has neither read.

A reason does make current a national build whose `release_certification.json`
is missing or records no `comparison.reference.selection`, as for a rollback
to a build certified before these rules: its
`<country>_national_reference_is_current_build` outcome is then
`evidence_absent`, which blocks the promotion group, so without a reason it is
refused.

## Tests

`packages/microcosm-build/tests/engine_free/shared/test_automatic_publication.py`
holds the rules' tests. Its folders get a report and check results from
`test_support.microcosm_build.verified_folders.verify_folder`. The build
package's `conftest.py` makes `release_is_verified` false for every other
test, which is about the contract, simulation, hand-over or collector steps
and has no report; a test marked `report_rules` sees the real function.
