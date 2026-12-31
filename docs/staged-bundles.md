# Staged bundles

A staged bundle is a build's files, uploaded under `staged/<run ID>/` of a
Hugging Face dataset repository so the team can inspect the build without
publishing it: staging never writes `releases/` or `releases.json`. Each
bundle holds the files its build lists, its build manifest, and two
sidecars: `staged_manifest.json`, which lists every file with its SHA-256,
and `sha256sums.txt`. The collector reads new bundles and builds their
calibration trees for the staging pages.

## Where bundles go

`staging_repository(release)` in `microcosm.build.build_folder_staging`
names the repository a release's bundles go to. For a release with a dataset
registry entry it is the one the entry names
(`DatasetSpec.staged_bundle_repo` in `microcosm.data.registry`); for the US
and UK releases that is the country's staging repository, the one that also
holds the builds' run files under `runs/<run ID>/`. The receipt donor
release, which has no registry entry, stages to the US staging repository,
and a BE release to the staging repository BE's release contract names
(`hf.staging_repo`). Any other release has none, and staging it needs
`--repo-id`:

| Releases | Repository | Where its name is set |
|---|---|---|
| `microcosm-us-2024-national`, `microcosm-us-2024-local`, `microcosm-us-2024-receipt-donor` | The US staging repository | `_US_STAGING_REPOSITORY` in `microcosm.data.registry` (the receipt donor takes the national release's) |
| `microcosm-uk-2024-25-national`, `microcosm-uk-2024-25-dense`, `populace-uk-2023` | The UK staging repository | `_UK_STAGING_REPOSITORY` in `microcosm.data.registry`, equal to `UK_STAGING_REPOSITORY` in `microcosm.build.uk_runtime.staging` |

Until December 2026 UK bundles went to the UK release repository. Those
bundles stay there until they are deleted by name; a build resumed from a
commit before the change still stages there, and
`tools/stage_uk_rowwise_candidate.py` records or resumes a run's staging
there when the run's manifest holds a landed staged record or the build's
hand-over record of the run ID; any other re-stage goes to the UK staging
repository unless `--repo-id` names another.

## Staging a build folder

`microcosm-stage-release-build` stages a build folder (`<out>/releases/<release>/`)
once `microcosm-verify-release-build` has verified it
([build-verification.md](build-verification.md)): the folder's release
manifest must list `verification_report.json`, and the bundle carries the
report and the `check_results.json` it names. A build is staged whatever its
report's verdict. A folder without a report is refused, with or without
`--local-only`; so a build the verification command refuses can't be staged
with this command. The US source-enrichment tools verify their builds with
the promotion group skipped and then stage them
([us-native-spm-role-source-enrichment.md](us-native-spm-role-source-enrichment.md#one-run-certify-verify-stage-and-upload)).
`tools/assemble_spec_release_dir.py` stages each BE build once it has
verified it.

The run ID is `<build>-v<verified_at>`, the report's verification time as
`YYYYMMDDTHHMMSSZ`, unless `--run-id` names another. A build verified again
therefore stages as a second bundle beside the first. Before it hands
anything over, the command reads `staged/<run ID>/staged_manifest.json` in
the destination (`build_folder_staging.staged_report_state`):

| What `staged/<run ID>/` holds | What the command does |
|---|---|
| Nothing it can read, or another build | Hands the bundle over; the emitter refuses a folder that holds other files (`REMOTE_DIFFERS`) |
| This build, with the folder's verification report | Hands nothing over when the sidecar folder's `staged_dataset.json` already records the bundle, and exits 0 with that record; otherwise hands it over again, keeping the staged bundle's expiry, and the emitter answers `already_staged` |
| This build, with another verification report | Refuses and exits 1, naming the command that stages the folder under its default run ID |

## Expiry

Every `staged_manifest.json` Microcosm writes records `expires_at`, a UTC
time as `YYYY-MM-DDTHH:MM:SSZ`, 30 days after the bundle was staged
(`STAGED_BUNDLE_RETENTION` in `microcosm.build.staging_dataset`). The
expiry is the same for every bundle, whatever its build's checks found.
Bundles staged before December 2026 have no `expires_at`, and are never
deleted by age.

A UK build run with `--no-staging` or `--no-staged-dataset` stages no
bundle, so nothing expires; `--staging-local-only` and `--local-only` write
the sidecars, `expires_at` included, and upload nothing.

## The daily cleanup job

`.github/workflows/staged-bundle-cleanup.yml` runs every day at 04:17 UTC,
and on demand (`workflow_dispatch`), from `main`. It installs Microcosm and
the `microcosm-emitter` release `tools/installed-emitter/requirements.txt`
pins, then runs `microcosm-delete-expired-bundles`, which:

1. starts a short-lived emitter with only its Hugging Face module, and
   refuses one older than 0.24.0, the first release that deletes bundles;
2. checks, for each staging repository, that the emitter's credential can
   write it, before listing or deleting anything there;
3. lists `staged/<run ID>/` with each bundle's `expires_at`, fetching each
   `staged_manifest.json` from the Hub, never from the local cache, and
   trying a failed fetch once more; a repository with no `staged/` folder
   holds no bundles;
4. asks the emitter to delete each bundle whose `expires_at` has passed,
   one commit per bundle (`DeleteStagedBundle`);
5. reads each deletion's receipt until it is `deleted`, `already_absent`,
   `refused` or `failed`, for up to 30 minutes (`--wait-seconds`);
6. prints one line per bundle: its repository, run ID, expiry and outcome.
   A bundle not yet expired, or without an expiry, is `kept`, and so is one
   whose staged manifest is there but cannot be read.

It exits 0 only when every bundle it selected was deleted or already gone. A
repository it could not check or list, a staged manifest that is there but
could not be read, a refused or failed deletion, or one still pending when
the wait ends makes it exit 1; the next day's run asks for
a pending deletion again, since the runner's hand-over queue is discarded.

The job's token, the GitHub environment secret `HF_STAGING_CLEANUP_TOKEN` of
the `staging-cleanup` environment, can write only the three staging
repositories, and the environment admits runs from `main` only. Only the
step that runs the command receives it, as `HF_TOKEN`; the emitter that
step starts inherits it.

To delete particular bundles by hand, whatever their expiry, name the
repository and the run IDs, with a credential that can write it:

```bash
uv run microcosm-delete-expired-bundles \
  --repository <owner/name> --run-id <run ID> [--run-id <run ID> ...]
```

`--run-id` needs exactly one `--repository`.

## Stopping the job and undoing a deletion

`gh workflow disable staged-bundle-cleanup.yml --repo PolicyEngine/microcosm`
stops the job. A deletion is one commit, and the bundle's files stay in the
repository's history, so reverting that commit brings the bundle back.
