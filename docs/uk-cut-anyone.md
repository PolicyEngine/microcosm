# Building a UK national cut without the original builder's machine

Any team member or agent session with the credentials below can build, sign
and publish a Microcosm UK national cut. Its policyengine.py certification
pull request waits for the certification tool to read builds published into
their own folders (see [Certifying into policyengine.py](#certifying-into-policyenginepy)).
Each input comes from Hugging Face and is checked against the pins the build
itself enforces.

This is the short path. The step-by-step reference behind it stays in
[uk-national-release-assembly-runbook-806.md](uk-national-release-assembly-runbook-806.md).

**Status (2026-10-26).** The runner's steps have so far run end to end only
against stand-in tools. Its first real run, by Vahid Ahmadi from his own
laptop with his own registered key, is the last check before it is relied
on for a re-cut; until then the hand-run launchers stay the fallback.

## What you need

| Need | Where it comes from | Check |
|---|---|---|
| A clean checkout of `main` locked at the policyengine-uk you want | a "Lock policyengine-uk X" PR merged to main | `tools/run_uk_cut.py preflight` |
| `HF_TOKEN` | write access to `policyengine/populace-uk-private` and `policyengine/populace-uk-staging`, and read access to the input repos below | preflight |
| `microcosm-emitter`, at the release `minimum_emitter_version.json` names or later | `uv tool install microcosm-emitter`. The build hands every upload to it (#1460), and preflight starts it to check that `HF_TOKEN` can write both repos. A read-only token is refused there | preflight |
| `MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY` | a key registered **active** in `microcosm.data.gate_signing_keys` (see [Signing keys](#signing-keys)) | `python -m microcosm.data.gate_signing_keys check` |
| Cover under the UK Data Service licences for the FRS, SPI, WAS, LCFS, NTS, ETB and APS | the licence holders | access to the input repositories (below) |
| About 60 GB of free disk, AC power, a quiet host | the machine | preflight |

## One command

```bash
cd <clean checkout of main>
uv sync --all-packages --locked --extra uk
export HF_TOKEN=…
# The key goes to this one command, never to the whole shell:
MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY="$(security find-generic-password -a "$USER" -s microcosm-uk-gate-signing-key -w)" \
  uv run --no-sync python tools/run_uk_cut.py all --label sat24              # build, certify, assemble
# add --publish to publish the build without making it current
```

The runner passes the key on only to the steps that sign (spine, national
build, certification) or verify (assembly, publication); the dry run, the
scoring, the reform validation, the stage-1 comparison and the preflight
tests never see it.

Agent sessions on Max's build Mac read the team key, whose custodian is Max,
with `agent-secret get microcosm/uk-gate-signing-key-team maxghenis`, and
`HF_TOKEN` with `agent-secret get HUGGING_FACE_TOKEN_MAX maxghenis`.

`all` runs these steps in order:

1. `fetch`
2. `preflight`
3. `reference`: the current national build the cut compares with
   ([The reference build](#the-reference-build))
4. spine (one geographic clone, built as a release candidate on the three
   conditioned supports)
5. national dry run, then the national calibration
6. re-score, only when the build's comparison with the reference is missing
   or names another candidate or reference
7. reform validation (`tools/validate_uk_reforms.py`): HMRC's tax ready
   reckoner changes listed in
   `packages/microcosm-build/src/microcosm/build/uk/hmrc_ready_reckoner_reforms.json`,
   each simulated on the candidate in the pinned policyengine-uk, written to
   `national/reform_validation.json` beside HMRC's figures for 2026-27; run
   again only when that file is missing, incomplete, scored on another
   candidate or for another release. It loads the national file once, into
   one current-law simulation, and scores each reform, one after another, on
   a copy of that simulation with the reform applied and the copied values
   dropped. policyengine-uk keeps a copy of the file's arrays in a
   current-law simulation, so while a reform is scored the step holds three
   copies of them, one more than scoring
8. certify (before any check runs, the certifier checks the spine's geography
   binding, recomputes its area definition from the three conditioned
   supports the spine read, holds its recorded resource and stage artifact
   pins to the checkout's package, and refuses a reform validation that is
   missing, incomplete or for another candidate or release)
9. stage-1 comparison, against the reference (`--previous-h5` names another
   file)
10. assemble (the release carries `reform_validation.json`, which publication
    hands to the collector for the dashboard)
11. publish preflight
12. publish (with `--publish`)

The national step refuses to build until the degenerate-surface register's
reviewed exclusion of `household.atomic_area_basis` applies on the national
line and is in force on the build's review date (microcosm#931). The certify
step reads the register again on the day it runs.

Every step first checks whether its outputs already exist and verify, and
skips itself if they do. So when a run stops, fix the cause and run the same
command again.

Nothing is overwritten:

- An unfinished spine attempt is left for you to inspect. The builder
  deletes a spine's sidecars when it starts, including a gate-blocked
  attempt's signed report, so a retry needs `--retry-spine`, which moves the
  whole attempt to `spine.failed-<time>` first.
- An unfinished national run is moved aside only with `--retry-national`.
- A score receipt, a reform validation, a certification or a stage-1
  comparison that is redone keeps the earlier one as
  `<name>.superseded-<time>`. A certification is redone when the reform
  validation it checked has been redone since.
- An existing release directory is never re-assembled.

Other subcommands:

- `status --label L`: where each step stands.
- `fetch`: install and verify the inputs only.
- `preflight --label L`: every check, with nothing built.
- `inputs`: the resolved pins.

Outputs go to `~/microcosm-uk-work`, outside any repository, because they
derive from licensed data:

| Path | Contents |
|---|---|
| `inputs/` | shared verified inputs |
| `cuts/<label>-<sha9>/reference/` | the build the cut compares with: its dataset, its record (`reference.json`) and the evidence the gates read from it |
| `cuts/<label>-<sha9>/spine/` | the spine |
| `cuts/<label>-<sha9>/national/` | the calibration run |
| `cuts/<label>-<sha9>/release/` | the assembled release |
| `cuts/<label>-<sha9>/logs/` | one log per step |
| `cuts/<label>-<sha9>/cut_receipt.json` | commit, engine, the signing key's fingerprint (from the signed reports), input pins, step timings, build |

If the machine runs a disk cleaner, keep it away from the work directory for
the length of a run. On a host booked through a reservation tool, pass
`--reservation-tool <path> --reservation-caller <name>`: preflight then asks
`<tool> allowed <name>` before anything is built, and fails if the tool is
missing. Without them no reservation is checked.

### What it will not do

- **It never moves a default.** `--publish` publishes the build into its own
  folder through the emitter (`microcosm-publish-release-build`, run as
  `python -m microcosm.build.release_publication`), which lists it in
  `populace-uk-private`'s `releases.json` without making it the release's
  current build. A rerun publishes nothing once `releases.json` lists it.
- **It never promotes.** Promotion (`microcosm-publish-release-build
  --promote`) is a separate, reviewed call. The runner prints the command for
  it.
- **It never publishes to the public Orrery.** No build uploads its graph:
  the national build's staged bundle submits the graph's inputs to the
  collector, which keeps a licensed build's graph private
  ([orrery-publication.md](orrery-publication.md)).
- **It never certifies into policyengine.py.** That is a pull request in
  another repository; see [Certifying into policyengine.py](#certifying-into-policyenginepy).
- **It builds only from main.** It refuses a commit that is not on
  `origin/main`, unless you pass `--allow-off-main "<who agreed and why>"` for
  a pushed commit.

### When the build Mac can't: Modal

`tools/modal_uk_cut.py` runs the same command in a Modal container, for when
the Mac is busy, short of disk or asleep. The container:

- clones a pushed commit on main;
- syncs that commit's own lock with the `uk` extra;
- runs the `microcosm-emitter` its image installs, at or above the release
  `minimum_emitter_version.json` names in the checkout you launch from, as
  the US Modal image does. The build checks the minimum of the commit it
  clones, so the plan refuses a commit whose minimum is higher: launch from
  a checkout at or after that commit. Like the US image, the image first
  drops the compromised eMudhra certificate authorities (an upgraded CA
  store, a hash-pinned pip, uv 0.13.4 and a certifi floor) before it
  downloads anything;
- keeps the work directory, with its inputs and every step's outputs, on the
  `microcosm-uk-cuts` volume, so a rerun resumes.

**Processing UKDS microdata on Modal needs the data owners' OK before first
use.** Three things move to Modal with a run:

- `HF_TOKEN` and the signing key, as an ephemeral secret attached to that
  run only. Modal holds both for the run; no named workspace secret keeps
  them. A key used there is then also held on Modal, and its registry
  entry's `held_in` must say so first.
- The UKDS inputs and every output, on the `microcosm-uk-cuts` volume, which
  anyone in the Modal workspace can read. Only a workspace or environment
  restricted to licensed users may hold it.
- The app and its image, built from the pushed commit.

Planning contacts no Modal service and sends nothing. `modal run` creates
the app before its entrypoint can refuse, so it attaches the credentials
only when `MICROCOSM_UK_CUT_MODAL_RUN=1` is set:

```bash
python tools/modal_uk_cut.py --commit <sha on main> --label sat24                         # plan, sends nothing
MICROCOSM_UK_CUT_MODAL_RUN=1 modal run --detach tools/modal_uk_cut.py --commit <sha> --label sat24 --run [--publish]  # paid
```

## Inputs

`tools/uk_cut_inputs.json` says where each input lives. Every expected digest
is read at run time from the pins the build already checks:
`uk/source_stages.json`, `uk/frs_release.json`, `uk/chronicle_feed.json`,
`uk/gates.json` and the conditioned atomic-area support register in
`uk/spec/sources.yaml`. A file is installed only if it is byte-identical to
what the build will accept, and nothing unverified is ever left at an input's
path.
The build the cut compares with is not a fixed input: the `reference` step
resolves it ([The reference build](#the-reference-build)).

**Who can read them.** `policyengine/microcosm-uk-build-inputs`,
`policyengine/populace-uk-private` and `policyengine/populace-uk-staging` are
private. `policyengine/policyengine-uk-data-private`, which holds the UKDS
zips, is a *gated* model repository: anyone can see its file list, and its
files download only after an access request is approved. So that approval
is what admits a builder to the licensed inputs.

| Input | Hosted at | State |
|---|---|---|
| FRS 2024-25 (14 tabs) | `policyengine/policyengine-uk-data-private` `frs_2024_25.zip` @ `a2039519` (gated) | fetched, every member matches its pin |
| SPI 2022-23, WAS round 8, ETB 1977-2024 | the same repo's `spi_2022_23.zip`, `was_2006_22.zip`, `etb_1977_24.zip` | fetched, matches |
| HMRC personal incomes ODS | gov.uk URL pinned in `source_stages.json` | fetched, matches |
| Chronicle UK consumer artifact (about 8 GB) | `policyengine/microcosm-uk-build-inputs` `chronicle-uk/<the feed's source commit>/`, read at main | fetched, both files match the feed pin. The path follows `chronicle_feed.json`, so each re-pin needs its artifact hosted (below). 64753803's (main's pin since PolicyEngine/chronicle#411) was uploaded on 2026-11-06 from a local build that matches both digests; 272c987's on 2026-10-26 from the build #1359 pinned; abf0921's was rebuilt on Modal and reproduced the pin byte for byte |
| NTS 2002-2024 (6 tabs) | `policyengine-uk-data-private` `nts_2002_24.zip` @ `559b69e9` | fetched, every member matches its pin |
| LCFS 2024-25 (2 tabs) | `policyengine-uk-data-private` `lcfs_2024_25.zip` @ `11051052` (a repack of the extracted files) | fetched, every member matches its pin |
| APS April 2024-March 2025 (1 tab) | `policyengine-uk-data-private` `aps_2024_25.zip` @ `ebebd1e0` (a repack of the extracted files) | fetched, the member matches its pin |
| Conditioned atomic-area supports (3 files, microcosm#931) | `policyengine/microcosm-uk-build-inputs` `atomic-area-supports/<the sha256 of their pins as canonical JSON>/`, read at main | pinned to `sources.yaml`'s conditioned register, which the spine holds `--atomic-support-ew`, `--atomic-support-scotland` and `--atomic-support-ni` to. They are the files `tools/build_uk_conditioned_area_supports.py` writes from public statistics only. The path follows the register, so each re-pin needs its set hosted at the path `run_uk_cut.py inputs` prints. Files already in `inputs/atomic_area_supports/` are verified like any other input and kept |

### NTS, LCFS and APS

Each was uploaded once by a UKDS licence holder (NTS and LCFS on 2026-10-25,
APS on 2026-11-06) and is pinned by revision and archive sha256 in
`tools/uk_cut_inputs.json`:

- `nts_2002_24.zip` is the UK Data Service TAB download of SN 5340 (19th
  edition), unchanged.
- `lcfs_2024_25.zip` (SN 9603, 2nd edition, TAB) is a repack of the
  extracted files: all seven tabs and the two mrdoc workbooks, under
  `lcfs_2024_25/`. The original download zip was no longer available.
- `aps_2024_25.zip` (SN 9408, 1st edition, TAB) is a repack of the
  extracted files for the same reason: the person tab, the file information,
  `read9408.htm` and the mrdoc folder, under `aps_2024_25/`.

The NTS vehicle tab, which `lcfs_consumption` reads since #1426, and the APS
tab, which `aps_occupation` reads since #1511 (#1490), are fetched like the
others. The vehicle tab is in the NTS download already, so it needed no
upload.

The runner finds each tab by name inside the zip and checks it against its
pin, so the folder layout inside does not matter. To check them without
building anything:

```bash
uv run --no-sync python tools/run_uk_cut.py fetch --only nts_2002_2024 --only lcfs_2024_25 --only aps_2024_25
```

A tab that differs from its pin is refused by name: that upload is a
different edition from the one the build was reviewed against. A
re-upload needs its new revision and archive sha256 pinned in
`tools/uk_cut_inputs.json`.

### Rebuilding the Chronicle artifact

The UK feed is built from the public Chronicle repository. It reads its
committed source files plus two DESNZ workbooks, which it fetches from the
publisher by pinned sha256 (`LEDGER_SOURCE_ARTIFACT_FETCH=1`). No R2
credentials are needed. The bundle needs tens of gigabytes, so it runs on
Modal:

```bash
python tools/modal_rebuild_uk_chronicle_artifact.py                          # plan, sends nothing
HF_TOKEN=… MICROCOSM_UK_CHRONICLE_MODAL_UPLOAD=1 \
  modal run --detach tools/modal_rebuild_uk_chronicle_artifact.py --build --upload   # rebuild and host
```

The artifact is uploaded under `chronicle-uk/<commit>/` only when both of its
digests match `chronicle_feed.json`. The 2026-10-22 rebuild reproduced both
(bundle 2h24m, artifact 30 min, peak memory 35.5 GB). Otherwise only the receipt and the bundle
reports go to `diagnostic/`, so the difference can be traced. `modal run`
creates the app before its entrypoint runs, so the token, which can write to
the private repositories, is attached only with
`MICROCOSM_UK_CHRONICLE_MODAL_UPLOAD=1`. It then goes to Modal as an
ephemeral secret for that run; no named workspace secret keeps it. A rebuild
without `--upload` sends no credential at all.

As the US Modal image does, the rebuild's image stops trusting emSign ECC Root
CA - G3, the eMudhra root that certifi and Debian distrust over eMudhra's
disclosed intermediate keys, before it downloads anything else. It upgrades
`ca-certificates`, replaces the base's pip with a hash-pinned pip 26.2.2, and
installs uv 0.13.4 and certifi 2026.10.19 or later beside `huggingface_hub`.
uv 0.13.4 installs Python 3.14.8, where the app's earlier uv 0.11.7 installed
3.14.4; the receipt records the one used.

### The reference build

A cut checks and certifies its candidate against the current build of the
national line, as `releases.json` in `policyengine/populace-uk-private` names
it (microcosm#1095). Until then every cut compared with the enhanced FRS.

The `reference` step resolves that build once per cut. It refuses a build
that is withdrawn or whose `release_certification.json` is not shippable,
names another file or was signed by an unregistered key. It downloads the
dataset, checks its sha256 and writes four files to
`cuts/<label>-<sha9>/reference/`:

- the dataset;
- `reference.json`, the record every later step reads, so a promotion while
  the cut runs does not change what it is compared with;
- `input_mass_reference.json`, the build's input-mass totals and carriers at
  its own solved weights, for the input-mass gate;
- `reference_surface.json`, the columns it exports and the loader inputs it
  carries, names and flags only, for the export-surface and input-coverage
  gates.

The totals are licensed-data aggregates and stay in the work directory like
the dataset. The candidate's score against the reference is a report with no
verdict (`score_vs_reference.json`); the certification records the reference
it was checked against.

To see what a cut would compare with now, without downloading anything:

```bash
uv run --no-sync python tools/resolve_uk_reference.py --release microcosm-uk-2024-25-national --check
```

`--re-resolve-reference` sets a cut's reference aside (as
`reference.superseded-<time>`) and resolves the current build again; the
score and the certification then run again against it.

It refuses to move to the cut's own candidate, which becomes the current build
once the cut is promoted. A build withdrawn after the fetch stops the certify
and publish steps, even once the cut is certified, and `status` says so; the
cut keeps its record until `--re-resolve-reference` moves it, which certifies
the cut again.

A line with no current build (a new line, or one whose only current build
was withdrawn, `current: null`) refuses at the reference step. Pin one of its
listed builds instead, with `--reference-build <build>` here or `--build` on
`tools/resolve_uk_reference.py`. A pinned build passes the same certification
checks as the current one and is refused if withdrawn. The record and the
certification mark it `pinned`. A cut that already compares with another
build keeps it unless `--re-resolve-reference` is given too. The release ids
and the registry year are code constants, so the next FRS year needs a code
change.

Every check compares a cut with the build before it, so the certification
also records the change since a fixed baseline:
- each input column's total as a ratio of the baseline's;
- each column that has left that chain, with why and its last ratio;
- the inputs the baseline carried;
- which of those this build no longer carries.

The chain starts at the build each line compared with first (for the national
line, eeb6093e). Each cut continues its reference's record, multiplying in
the ratios its own input-mass gate measures, so no baseline dataset is ever
loaded. It continues from the reference's certification kept beside it, which
a resumed cut keeps again if the copy is missing.

A column leaves the chain when it is absent on a side, when the reference's
total is zero, or when one or two source households carry it on a side (its
figures are withheld). It stays listed in every later certification, with the
reason and the last ratio the chain recorded for it. A national chain that
starts at any build but eeb6093e (a pinned build certified before the record
began, say) has restarted, and the certification records `restarted_from`.
The record carries no verdict. The dense line's published evidence carries
none of these gates, so its chain restarts at each reference.

## Signing keys

Gate reports, release-cut certifications and dense gate reports are signed
with HMAC-SHA256. Verification now also requires the key's fingerprint to be
registered in `microcosm.data.gate_signing_keys`. Before this, any key that
signed a report also verified it.

Each registered key has a status:

- **active**: signs and verifies.
- **retired**: verifies the cuts it already signed, but signs nothing new.
- **revoked**: does neither.

Every UK signer refuses an unregistered or retired key:

- the gate battery;
- the certifier;
- the scoped re-signer;
- the national role, which checks before it loads any input. Before, a
  missing key failed only after the solve.

HMAC verification needs the secret that signed. So a cut is signed,
certified and published by one key holder, and the registry holds one key
per builder rather than one shared secret. The runner holds a cut to that:
its preflight refuses to resume a cut under any key but the one its signed
reports name (`attestation.signing_key_sha256`), and `cut_receipt.json`
records that signer, whoever resumed it.

| Label | Fingerprint | Held by | Status |
|---|---|---|---|
| `uk-gate-juaristi22-2026` | `66bf0e29…` | María Juaristi's build machine | active; signed every cut on record |
| `uk-gate-team-2026` | `dd31e325…` | Max Ghenis: agent-secret `microcosm/uk-gate-signing-key-team` on his build Mac, readable by agent sessions on that Mac | active |
| `uk-gate-vahid-ahmadi-2026` | `e9ab40bd…` | Vahid Ahmadi: his laptop's login keychain, service `microcosm-uk-gate-signing-key` | active |

**Add a builder or rotate a key.**

1. On macOS, run `uv run --no-sync python -m microcosm.data.gate_signing_keys
   generate --keychain-service microcosm-uk-gate-signing-key`. It stores the
   key in your login keychain through `security -i` on stdin, so the key is
   in no process list, reads it back, and prints only its fingerprint. It
   never replaces an item that is already there. Elsewhere, pipe
   `generate`'s stdout straight into a secret store: it refuses to print a
   key to a terminal, where scrollback and agent transcripts would keep it.
2. Never commit, post or print the key.
3. Open a pull request that adds the fingerprint as `active`.
4. To rotate, store the new key under a new `--keychain-service` name, so
   the old key stays held. Then set the old entry to `retired` with a
   `retired_on` date, in the same or a later PR. Its cuts still verify, but
   only for someone who still holds that key.

A key stored this way is readable, with no prompt, by any process running
as your user that asks `security find-generic-password -w`, which is how the
recipes above read it. The login keychain, like Max's agent store, shields
the key from other users, not from your own agent sessions.

**Revoke a leaked key.** Set it to `revoked`. Every cut it signed then fails
verification, so re-sign or withdraw those cuts.

**What the signature does not prove.** The reports are signed with HMAC,
which is symmetric, so:

- Verifying a cut needs the secret that signed it, and whoever can verify
  can also sign. A "certified" cut is its key holder vouching for their own
  reports. policyengine.py and anyone downstream rely on Hugging Face write
  access to the private repositories and on this reviewed registry, not on
  a signature they can check themselves.
- Retiring a key stops the registry's checks from accepting new signatures
  from it, but `retired_on` is only recorded: whoever still holds a retired
  key can mint reports that verify.
- Revocation binds only checkouts and wheels that include the revoking
  commit.

A public-key scheme (Ed25519) would let the registry hold public keys and
anyone verify; that is tracked in microcosm#1406.

## Certifying into policyengine.py

```bash
uv run --no-sync python tools/certify_uk_cut_in_policyengine_py.py \
  --national-build uk-frs-calibration-attempt-<ts>-<id> \
  (--dense-build <local-area build> | --keep-regional-release | --area-coded-national-uri <uri> | --drop-regional-release) \
  --pepy-repo <your clone of PolicyEngine/policyengine.py> \
  [--national-data-commit <commit>] [--dense-data-commit <commit>] \
  [--max-load1 <load>] [--min-free-gb <GB>] [--push --open-pr]
```

Builds are named as `releases.json` names them, the national build in
`microcosm-uk-2024-25-national` and the local-area build in
`microcosm-uk-2024-25-dense`. `policyengine/populace-uk-private` publishes
each build into its own folder, `releases/<release>/<build>/`, with no tag,
and policyengine.py refuses a tagged manifest from a repository with
`releases.json` (policyengine.py#683), so the script takes no tag. A build
need not be current: a certificate pins one build.

Each build is certified from its folder at the commit that published it,
which the script asks the Hub for: the last commit of the build's
`release_manifest.json` on `main`, since a build folder never changes. To pin
another commit that holds the folder, such as the `commit` that
`microcosm-publish-release-build` printed, pass `--national-data-commit` or
`--dense-data-commit`: a full 40-character commit in `main`'s history, since a
commit on another ref may hold an edited copy of the folder.
`--keep-regional-release` reads the local-area build at the folder and commit
the current bundle pins. `--resume-worktree` refuses a worktree whose modified
bundle pins another national commit, or routes regions elsewhere than this
run would (including none), because the first attempt's constant rewrite
already moved the constants to its own builds.

The policyengine.py base (`--base-ref`) must read builds in their own folders
(`read_build_folder`, policyengine.py#683); a base without it refuses before
anything is downloaded.

Each heavy step first checks the host. The disk floor defaults to 55 GB
(`--min-free-gb`). There is no load limit unless you set one with
`--max-load1`, because a sensible limit depends on the machine.

For an accepted mismatch (see [Regions](#regions-the-dense-cut)), add
`--accept-regional-model-mismatch "<who accepted it and why>"`,
`--audited-by "<who ran the audit>"` (it appears in policyengine.py's public
bundle) and at least one `--regional-limitation "<text>"`. The base needs
policyengine.py#699's audit, and a base without it refuses before anything
is downloaded. The audit and `certify-data` also need `uv` and PyPI: both read the build
model through a pinned `uv` probe, and `certify-data` re-reads both models
rather than trusting the evidence's lists.

The certification commit and the pull request body credit nobody but the
git identity that commits. An agent session adds its own credit:
`--co-author "Claude Opus 5.5 <noreply@anthropic.com>"` (repeatable) for the
commit trailer, and `--pr-body-footer "🤖 Generated with [Claude Code](https://claude.com/claude-code)"`
for the body.

The script does the mechanical part of what policyengine.py#685 and #766 did
by hand, on a new branch from policyengine.py's main.

**Before writing anything:**

- It refuses if another writer is already certifying the build: an open pull
  request that names the build, or any open pull request or branch whose name
  contains `certify-uk-<id>`, including suffixed ones such as
  `certify-uk-a133f37a-national`. If it cannot read either listing, it
  refuses rather than passing.
- It refuses a build that `releases.json` at `main`, downloaded afresh, does
  not list or has withdrawn, as `certify-data` would.
- It reads each build's manifest from its folder at its commit, and refuses
  one that names another release or build.
- It refuses a regional build made with another policyengine-uk, naming the
  routes, and a kept regional release in `populace-uk-private` that is not a
  build in its own folder.

**Then:**

1. `certify-data` at the national build's own model, with each build's
   folder manifest at its commit
   (`hf://dataset/policyengine/populace-uk-private@<commit>/releases/<release>/<build>/release_manifest.json`).
   The certificate follows the bundle's shared core pin
   (`core_binding: bundle_pin`), policyengine.py's default, so the pin can
   move with another country without re-certifying the UK. `--core-version`
   binds the certificate to one core and moves the pin to it
   (`core_binding: certified`); use it only when the release must not run on
   any other core.
2. `uv lock` and `release_lock.py`.
3. `generate --include-tros`.
4. policyengine.py's own certified-constant rewrite, plus the local-area
   build's name and commit. If the previous local-area build shared a commit
   with a national build, its commit constants are left for a person, and the
   pull request body says so.
5. The household snapshots.
6. `check --published-spm --include-tros --strict-tros`.
7. The UC floor.
8. The tests.

It commits. It pushes and opens a draft only when asked. The pull request
body lists what needs a person: the UC floor acceptance, any dataset overlays
certification dropped, warnings and failing tests. Its commands show paths
relative to the worktree and the home directory, and the bundle records the
constant rewrite is passed only by their size.

## The dense spine alone

The dense line's spine carries 15 geographic clones of every household
(microcosm#931), so it needs far more memory than the national cut's
one-clone spine. `dense-spine` builds only that spine, on a machine large
enough for it. The dense calibration then runs wherever the spine's files
are copied to.

```bash
cd <clean checkout of the commit to build>
uv sync --all-packages --locked --extra uk
export HF_TOKEN=…
MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY="$(security find-generic-password -a "$USER" -s microcosm-uk-gate-signing-key -w)" \
  uv run --no-sync python tools/run_uk_cut.py dense-spine --label k15
# a pushed commit not on main also takes --allow-off-main '<who agreed and why>'
```

It first refuses a host with less than 72 GiB of physical memory, before
it fetches anything; `--min-memory-gib` lowers that floor. It fetches every
input but the Chronicle artifact. Then it checks the checkout, the
environment, the signing key, the registers' expiries and the host: 400 GB
of free disk by default, which `--min-free-gb` changes, and the memory floor
again. A release-candidate spine is shippable
only once a registered key signs it, so the key must be registered
**active** ([Signing keys](#signing-keys)). It
needs no emitter, reference or publication access, and its telemetry stays
local. It builds the spine as a release candidate at 15 clones, with
`--stage-profile-dir`:

| Path | What it holds |
|---|---|
| `cuts/<label>-<sha9>/dense-spine/` | the spine H5 with its `.sha256`, `.build.json`, `.spine_gates.json` and `.hmrc_replay.json` sidecars, and the checkpoint store a resumed build reads |
| `cuts/<label>-<sha9>/dense-spine-profile/stage_profile.json` | each graph node's peak memory and wall time. A node that fails keeps its failure message there, so the folder lies outside every checkout |
| `cuts/<label>-<sha9>/dense-spine-handoff/` | hard links to the files a dense build binds, and to the profile |

The command is resumable: a done spine is not built again, and an
unfinished attempt stays until `--retry-spine` moves it, and its profile,
aside. Once the spine is done, the command prints its upload, a separate,
deliberate call that needs `HF_TOKEN` to write to
`policyengine/microcosm-uk-build-inputs`:

```bash
uv run --no-sync hf upload policyengine/microcosm-uk-build-inputs \
  <work dir>/cuts/<label>-<sha9>/dense-spine-handoff spines/<label>-<sha9> \
  --repo-type dataset --commit-message 'UK dense spine <label>-<sha9> (microcosm#931)'
```

A dense build binds the uploaded spine with `--input-h5`, `--input-sha256`
(the digest in the `.sha256` file) and, for a release candidate,
`--spine-support-ew`, `--spine-support-scotland` and `--spine-support-ni`.
The release checks hold the bound spine's resource and stage artifact pins,
the digests of its spine gate declarations, its gate list and policyengine-uk
to the checkout's, so an edit of a spine gate's notes stops the spine binding.
They do not hold
the stage code, the stage declarations or a resource a stage reads without
declaring it, so build the dense line at the spine's commit.

**Cost.** The first full-sample spine at 15 clones (24 Nov) peaked at 68.4
GiB of memory in `hmrc_spi_income_spine`, with 54.6 GiB in `nts_bus_travel`
and 43.7 GiB in `salary_sacrifice`. Its stage nodes took 2.7 hours in all,
and its H5 is 6.9 GB. So build it on a machine with more than 64 GiB of RAM;
96 GiB or more leaves room for the rest of the system. For scale, the
one-clone full-sample spine took 46 minutes, 21 GB of peak memory and a 15
GB checkpoint store (17 Nov). The command checks for 400 GB of free disk
(`--min-free-gb` sets another floor). It refuses a host with less than 72
GiB of physical memory, so a 64 GiB host stops before it fetches the inputs
(`--min-memory-gib` lowers the floor). The profile records each build's own
figures.

## Regions: the dense cut

policyengine.py routes constituency and local-authority runs only to a dense
cut that covers the certified policyengine-uk. A dense build takes hours, and
its two-build sign-off longer, so a national cut can move to a newer
policyengine-uk before a dense cut on that version exists. There are four
routes:

1. **Ship together.** Build a dense cut on the same version, from a spine of
   15 clones built as a release candidate ([The dense spine
   alone](#the-dense-spine-alone), then the
   [dense runbook](uk-dense-release-assembly-runbook-762.md)). This is correct
   but slow. Like every cut since microcosm#931, it needs the three
   conditioned atomic-area supports (see [Inputs](#inputs)).
   The policyengine-uk 2.151.0 pair (national `a6299504`, dense `c9df4b86`)
   went this way.
2. **Accept the older dense cut, recorded as a mismatch.** policyengine.py
   accepts this only with audited evidence (policyengine.py#699).
   - Area receipts are already uncertified: the certificate covers the
     national dataset only (policyengine.py#685).
   - policyengine-uk loads an older file under a newer model, skipping
     stored columns the model no longer defines. Inputs added since the
     build model default in area runs, and the mismatch record lists them.
3. **Drop routing.** sim-api then cannot serve the UK default's constituency
   and local-authority runs.
4. **An enhanced-FRS release that claims the version.** This needs a new
   uk-data release on Max's go.

**Measured cost of route 2.** This is measured on the 2.132.6 dense file's
own columns (2026-10-23), under policyengine-uk 2.147.2. The UK hub's
rehearsal probe agrees.

- No stored column is dropped on load.
- `pip_dl_category` and `pip_m_category` became formulas in 2.144.0, but the
  file's stored values still load.
- 16 inputs take their defaults in area runs, where the build model computed
  them or did not have them:
  - `salary_sacrifice_returned_to_income` and `local_bus_uncapped_single_fare`;
  - the property flags and debts (`additional_residential_property_purchased`,
    `non_residential_property_purchased`, `non_residential_property_secured_debt`,
    `other_residential_property_secured_debt`);
  - pension inputs (`defined_benefit_pension_share`,
    `pension_annual_allowance_taxable_lump_sum_death_benefits`,
    `pension_contributions_via_salary_sacrifice_pre_2015`);
  - `directly_held_shares`, `unit_and_investment_trusts`,
    `early_years_school_start_deferred`, `is_full_year_category_a_director`
    and `war_widows_pension_reported`;
  - `pip_dl_points` and `pip_m_points`, unused while the stored categories load.
- National figures are unaffected. An area breakdown of a reform that works
  through any of these inputs would be wrong.
- `tools/certify_uk_cut_in_policyengine_py.py` measures this whenever a
  mismatch is accepted, with policyengine.py's own audit:
  - it downloads every regional microdata H5 from the build's folder at the
    build's commit (a file in another repository at its own revision), and
    checks its sha256;
  - in the certification worktree it installs the target policyengine-uk
    and core, and runs `scripts/audit_regional_input_surface.py`, which reads
    only column names and measures them against the regional cut's build
    model (from its manifest) and the target model;
  - it refuses evidence that is not build-relative (schema 2) or that drops
    a stored column, and passes the evidence to `certify-data`.

  The pull request lists the defaulted inputs, the count of stored columns
  neither model defines (recorded only, such as the area codes) and the
  recorded limitations. There is no override for a dropped column.

Routes 3 and 4 are not recommended. Which route a cut takes is María's
call.
