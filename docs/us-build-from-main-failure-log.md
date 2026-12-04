# Failure log for a US build from main

This log follows the gates a US national build from `main` reaches. Each entry names what refuses, links
its code, and gives the message or condition. `from the code` marks a refusal read in the code.
`predicted` marks a stop the code and a run's settings or host point to. `observed` marks a stop a run
hit, with the run's commit and log line.

## The run

The pin for 1 December 2026 is
[88fadfa8fc21a1b4418055d03a00ce7f3158ebd2](https://github.com/PolicyEngine/microcosm/commit/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2).
Git records the merge at 03:53:11 +04:00 on 1 December (23:53:11 UTC on 30 November).
Earlier runs keep their own commits.

A build starts with `ROUTE_A_ENV=<settings file> bash tools/route_a/route_a.sh` from a checkout of the
build commit. The settings name that pushed `COMMIT`, its inputs and the machine paths. The driver
first attempts to fetch refs. A real run takes a lock and, if the fetch failed, warns and continues
with the local refs. It hashes the inputs and checks the commit, its own files, the tool flags and the
installed emitter. `--resolve` (also `--dry-run`) fetches refs and performs the checks before the
lock and without launching a stage. It exits 1 on a failed fetch, 2 on input problems, or 0 if the
inputs pass. Read `resolve.log` for commit blockers even after exit 0. A build exits 1 on input or
commit problems
([route_a.sh#L45-L68](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L45-L68),
[route_a.sh#L677-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L677-L737)).

The driver creates missing worktrees detached and checks the HEAD and cleanliness of any existing
worktrees. A tree without a sync marker is synced with `UV_SYNC_PYTHON=3.14` by default. After worktree
setup, the driver waits for the overnight chain and checks the inputs again. It prefetches pinned
donors, then builds the local base with `--stage all` from income years 2023-2025, or takes an accepted
Modal base. The template uses `LOCATION_RULE=legacy`. `block_v1` needs a local base and a ladder
with per-block PUMAs.
The base must exit 0. Its preflight uses `PREFLIGHT_NEW_LINEAGE_ARGS` (`--new-lineage` in the template)
and accepts 0 or 2. `RELEASE_DESPITE_PREFLIGHT_FAIL=1` also accepts 1 there
([route_a.sh#L744-L781](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L744-L781),
[route_a.sh#L792-L814](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L792-L814),
[route_a.sh#L941-L1007](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L941-L1007),
[route_a.sh#L1014-L1034](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1014-L1034),
[route_a.env.example#L35-L58](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L35-L58)).

The driver retries a failed prefetch before the release. It runs one command per stage. For a pending
release it prepares the config and, with `ROUTE_A_DRY_RUN=1`, runs the release gates on the fresh base
or reuses a dry run already accepted for the same settings, accepting 0 or 2. If the release has no
`ACCEPTED` marker, `STOP_BEFORE_RELEASE=1` writes
`release.STOPPED` and exits 0, including on a restart that already has an acceptable release result.
The release uses `--base-h5` with the pinned feed, SSI basis and SCF extract. The template selects dense
`national_state`, 2,000-household batches and an export input-mass reference. Staging defaults to on
for the release and certification. `ROUTE_A_STAGING=0` passes `--no-staging` to both
([route_a.sh#L504-L572](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L504-L572),
[route_a.sh#L857-L864](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L857-L864),
[route_a.sh#L1042-L1091](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1042-L1091),
[route_a.env.example#L74-L99](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L74-L99)).

By default the driver writes `ROUTE_A_BUILT.json` and exits 0 for a build that passed, 3 for a retained
build with release-gate failures, or 4 if the base preflight was blocked and the build passed.
`--probe` requires an accepted build, runs five configured post-export checks on a 5% household sample
and exits 0 if both probe stages finish. `--rebuild` sets aside an uncertified build and its probe and builds a new
release on the accepted base. `--certify` (or `ROUTE_A_CERTIFY=1`) runs certification at the tier
`ROUTE_A_CERTIFY_TIER` selects (`certified` by default or `evidence`), then the release and publisher preflights. The release preflight accepts
0 or 2 and the publisher preflight requires 0. That route writes `ROUTE_A_DONE.json` on success or
`ROUTE_A_BLOCKED.json` and exits 4 when the gate preflights are blocked. The driver publishes nothing
([route_a.sh#L911-L915](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L911-L915),
[route_a.sh#L917-L939](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L917-L939),
[route_a.sh#L1131-L1218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1131-L1218),
[route_a.sh#L1224-L1259](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1224-L1259),
[route_a.sh#L1293-L1303](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1293-L1303)).

## Failures in run order

### 1. The driver refuses bad settings, a held lock or an invalid start (`from the code`)

An unknown flag, two modes, or a missing settings file exits 64. The driver also exits 64 on invalid
`ROUTE_A_STAGING`, `ROUTE_A_CERTIFY`, `STOP_BEFORE_RELEASE`, `ROUTE_A_DRY_RUN`, `LOCATION_RULE` or
`ROUTE_A_CERTIFY_TIER`. A set `ROUTE_A_EVIDENCE_FAILURE_OWNERS` needs an absolute path and the evidence tier
([route_a.sh#L45-L115](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L45-L115)).

A real run exits 75 if a live driver holds the run lock or the driver cannot take it. It exits 1 if
`COMMIT` is empty, or if it cannot resolve the build or preflight commit. The template leaves `COMMIT`
empty for the operator to set
([route_a.sh#L696-L713](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L696-L713),
[route_a.env.example#L35-L40](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L35-L40)).
`RELEASE_EXTRA_ARGS` refuses selection and exact-k flags, gate waivers, evidence or staging flags, and
driver-owned options such as `--out`. `--dense-default-dataset` requires `DENSE_RELEASE_D122=1`.
The driver invokes the fiscal-refresh tool with `--base-h5`. The separate exact-k launcher calls that
tool with its own arguments
([route_a.sh#L462-L477](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L462-L477),
[route_a.sh#L518-L525](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L518-L525),
[route_a.sh#L714-L714](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L714-L714),
[build_us_exact_k_ladder_release.py#L478-L510](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_exact_k_ladder_release.py#L478-L510)).
`--probe` stops before hashing inputs if the run folder has no accepted build
([route_a.sh#L718-L733](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L718-L733)).
The probe and certification of an accepted build skip the raw-input pass and still check the commit.

### 2. Missing, unreadable or mismatched files in `STORAGE` or other configured input paths stop startup (`predicted`)

`verify_inputs` checks the files listed in `input_rows` for a new build, including one with a Modal
base. These include three pooled ASEC H5s, the PUF pair, ACS 2022, three ASEC education archives, the
base and release ledger feeds, the legacy ladder on the default path, the SSI basis and the SCF
summary extract. Each of the optional QRF register and export reference settings adds a row if set
([route_a.sh#L201-L218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L201-L218)).
A missing file anywhere in those rows records `$role missing: $path`. For every present file, a
byte count that differs from its pin records `$role size $asize != $size: $path`. A failed hash
records `$role could not be read to hash it: $path`, and a readable digest that differs from its
pin records `$role sha256 $actual != $sha: $path`. The size and digest comparisons each apply when
their respective pin is present
([route_a.sh#L243-L261](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L243-L261)).
`sha_of` runs `openssl` from `PATH` and returns status 1 unless it gets a 64-digit lower-case hex digest
([route_a.sh#L228-L236](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L228-L236)).

The Route A README records that a macOS launchd job on 17 November 2026 (UTC) hit
`Operation not permitted` on an external drive with `/usr/bin/shasum`, `/usr/bin/openssl` and
`/usr/bin/python3`, while Homebrew OpenSSL and the worktree's Python could read the files.
The failure log's original commit `7e7de1471a` reports that `--resolve` found no input problems with
Homebrew first on `PATH`. The observer's name is unrecorded
([README.md#L232-L237](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L232-L237)).

When `EXPORT_MASS_REF_H5` is set, `--resolve` and a new build also read and hash that reference.
A missing or unreadable reference is an input problem even though the driver has no pin for it.
The template sets a path to the published export. An accepted build skips this input pass for
`--probe` or certification
([route_a.sh#L214-L218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L214-L218),
[route_a.sh#L243-L261](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L243-L261),
[route_a.sh#L679-L690](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L679-L690),
[route_a.sh#L718-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L718-L737),
[route_a.env.example#L91-L95](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L91-L95)).

A settings file that points `FEED` at main's feed but keeps the published run's size and digest
also fails this pass. The commit check tests the feed pin again against the build commit, as
described below
([route_a.sh#L254-L260](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L254-L260)).

### 3. The 2023-2025 pool needs `census_cps_2025.h5` and `asecpub26csv.zip` (`predicted`)

The driver pools income years 2023-2025 and writes out each year's file and pin
([route_a.sh#L157-L169](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L157-L169)).
It expects `census_cps_2025.h5`, `census_cps_2024.h5` and `census_cps_2023.h5` under `STORAGE`, and
`asecpub24csv.zip`, `asecpub25csv.zip` and `asecpub26csv.zip` under `EDU`
([route_a.sh#L203-L211](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L203-L211)).
A host with only the 2022-2024 pool lacks `census_cps_2025.h5`, 304,753,967 bytes, and `asecpub26csv.zip`,
139,103,894 bytes, and `verify_inputs` records `$role missing: $path` for each, as in entry 2
([asec_sources.py#L106-L112](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/asec_sources.py#L106-L112),
[education_assistance_source.py#L169-L190](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/education_assistance_source.py#L169-L190)).
`tools/fetch_us_asec_sources.py` resolves each H5 against its pin and prints its path
([fetch_us_asec_sources.py#L1-L19](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/fetch_us_asec_sources.py#L1-L19)).
`fetch_asec_education_assistance_source(year, cache_dir=EDU)` downloads an archive into `EDU`, verifies it and
extracts its person file there
([README.md#L122-L125](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L122-L125),
[education_assistance_source.py#L257-L350](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/education_assistance_source.py#L257-L350)).

Max Ghenis's update `14b0a0ca` records that on 18 November 2026 (UTC), the default `EDU` on a build Mac
held all three archives and the last archive matched its pin. The default `STORAGE` held none of the
three ASEC H5s, the PUF pair or ACS 2022. The update records a 17 November 2026 (UTC) SHA-256 check of the 304,753,967-byte
`census_cps_2025.h5` in `~/.cache/microcosm/asec/`. The observer's name is unrecorded. The driver checks
the paths under `STORAGE` and `EDU`
([route_a.env.example#L16-L19](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L16-L19),
[route_a.sh#L201-L211](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L201-L211)).

### 4. The SCF 2022 summary extract misses the pinned digest (`predicted`)

`scf_wealth.py` pins the Federal Reserve's 9 October 2026 republication of `scfp2022s.zip`.
María Juaristi's pinning commit `be5f61123f` records verification against the 17 November download.
The zip pin is `d4e139c69f6acf72c47512c7a204ae9a38d263781a9f0f51cdaecdf101d2d657`
and the `rscfp2022.dta` pin is `6ff73d5206ed9344a955ba66f8edee2d9f74297188f03e823346413cfacfc4e0`.
The reader identifies the member by its digest and divides its dollar columns by `4789 / 4376` to
restore 2022 dollars, leaving sentinel values alone
([scf_wealth.py#L162-L210](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py#L162-L210),
[scf_wealth.py#L601-L629](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py#L601-L629)).

The Federal Reserve's first replacement is tracked in [#1368](https://github.com/PolicyEngine/microcosm/issues/1368).
Max Ghenis's update `797bbc3fa4` records the 18 November 2026 (UTC) `curl -sI` check, which
reported 3,715,841 bytes and a last-modified date of 9 October 2026. The observer's name is unrecorded.
A [comment on #1368](https://github.com/PolicyEngine/microcosm/issues/1368#issuecomment-6966217460) the same
day reported the replacement member's SHA-256 and its size of 34,487,960 bytes. The commenter's name
is unrecorded in the local history.

The 30 November 2026 (UTC) fetch recorded in `14b0a0ca` had
`Last-Modified: Wed, 18 Nov 2026 15:38:13 GMT`. It was 3,668,441 bytes and hashed to
`474753142e74a474a93a46de2a3ffa3c11ba716fef6467006fe2413f31d23e79`. Its 34,487,960-byte
`rscfp2022.dta` hashed to `ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a`.
The observer's name is unrecorded. Max Ghenis's draft `1091a0e611` records the 18 November reissue and
the two digests. The draft that pins it, [#1833](https://github.com/PolicyEngine/microcosm/pull/1833),
has yet to merge at this pin.

`verify_inputs` checks the file named by `SCF` for 34,487,960 bytes and the pinned `6ff73d52…` digest.
The newly served member has the right size and fails the digest check. The template points `SCF` at
`~/.cache/microcosm/scf/rscfp2022.dta`. A missing file there also fails the input check
([route_a.env.example#L30-L33](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L30-L33),
[route_a.sh#L216-L218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L216-L218),
[route_a.sh#L249-L261](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L249-L261),
[route_a.sh#L734-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L734-L737)).

The later donor prefetch checks the SCF zip if the fetcher lacks a pinned cached member, even
when the `SCF` setting passes this input check.

### 5. The block location rule needs a ladder with per-block PUMAs (`from the code`)

With `LOCATION_RULE=block_v1`, `verify_inputs` opens an existing ladder as an NPZ and looks for
`puma.npy`. It records an input problem when the array is absent or the file cannot be opened. The base tool
flags are checked later, and the Modal registration supplies only a legacy base
([route_a.sh#L270-L294](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L270-L294),
[README.md#L436-L439](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L436-L439)).

For a new build the driver runs `verify_inputs` and then `check_commit`. It logs every problem before it stops
([route_a.sh#L729-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L729-L737)).
A run exits on `input problems (see above)` first and on `commit blockers (see above)` next, while `--resolve` exits
2 on input problems and only logs commit blockers
([route_a.sh#L685-L690](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L685-L690)).

### 6. The commit must carry the driver and meet the ancestry checks (`from the code`)

`check_commit` first checks that the build commit exists and is on a remote branch. It then checks
that it has `tools/route_a` and its listed driver and helper files match the executing checkout byte
for byte. It requires `origin/main` ancestry by default
([route_a.sh#L297-L336](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L297-L336)).

The feed, ASEC and crosswalk pin checks come next, followed by tool capabilities and the emitter.

### 7. A rerun from `main` must set the feed and crosswalk pins, or the driver refuses (`predicted`)

The driver keeps the published run's feed and crosswalk pins as its defaults on purpose
([route_a.sh#L131-L132](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L131-L132),
[#L171-L171](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L171-L171)).
Its comment says a rerun's settings must pin both at the chosen commit when `main` has changed them
([route_a.sh#L129-L130](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L129-L130)).
The settings template tells a rerun to set `FEED_SHA`, `FEED_BYTES` and `CROSSWALK_SHA` beside `FEED`, after
checking that commit's packaged pins, and it adds that `--resolve` names both of the commit's digests
([route_a.env.example#L21-L24](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L21-L24)).
The driver's test pins that choice, with the published digests when the settings leave them unset and the settings'
values when they set them
([test_route_a_driver.py#L110-L146](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/tests/engine_free/us/test_route_a_driver.py#L110-L146)).

At the pinned commit, `us/chronicle_feed.json` pins `facts_sha256` `1d45a89c…`. With the template's
`FEED` and the default pins, the first blocker is the feed
([chronicle_feed.json#L14-L14](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json#L14-L14),
[route_a.sh#L337-L344](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L337-L344)):

```
us/chronicle_feed.json at $full does not pin facts_sha256 $FEED_SHA (the release tool would refuse the feed); it pins ${pinned_feed:-no readable facts_sha256}: set FEED to that feed's file, FEED_SHA to its digest and FEED_BYTES to its size
```

The commit check refuses a commit whose `asec_sources.py` or `education_assistance_source.py` lacks one of the six
pins, and builds up to the November 2026 certified build keep the driver of their own commit
([route_a.sh#L346-L353](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L346-L353),
[#L157-L160](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L157-L160)).

The packaged crosswalk must exist at the build commit. Applying SHA-256 to the pinned crosswalk
blob's raw bytes from `git show` gives
`a347303fff3fea145f758488c43cb94355df5a8cb5e512552b2ee3791d2aa233`, so keeping the default pin
records this second blocker
([congressional_district_vintage_crosswalk.csv#L1-L1](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/data/congressional_district_vintage_crosswalk.csv#L1-L1),
[route_a.sh#L354-L364](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L354-L364)):

```
packaged CD vintage crosswalk at $full is $crosswalk, not $CROSSWALK_SHA: set CROSSWALK_SHA to it once the change is reviewed
```

In the 18 October rerun runbook, a separate check before the driver stops with
`REFUSED: main changed the release feed; review its pins/settings`
([us-route-a-rerun-20261018.md#L199-L201](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-route-a-rerun-20261018.md#L199-L201)).

### 8. The commit needs the driver's tool capabilities (`from the code`)

The check requires the feed-pin check and the base and release flags. With `LOCATION_RULE=block_v1`,
the base tool also needs `--location-rule` and `--location-seed`. It requires the certify
tool and `_certify_parser` even for a build-only run. The flag check reports a missing certification
parser even when the selected tier adds no flags. With the dry run enabled the commit must carry
its tool, and `--probe` needs both probe tools. The SPM role check and the configured gate-preflight
commit and flag checks also report blockers before a stage starts
([route_a.sh#L177-L180](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L177-L180),
[route_a.sh#L365-L439](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L365-L439),
[check_flags.py#L68-L85](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_flags.py#L68-L85),
[route_a.sh#L734-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L734-L737)).

### 9. An emitter older than the 0.17.0 minimum stops a run that requires telemetry (`predicted`)

A build starts the separately installed `microcosm-emitter` as its child process, for telemetry, Orrery graph
inputs and the Hugging Face hand-over of staging run files
([telemetry_emitter.py#L1-L11](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L1-L11)).
The adapter never starts an emitter older than its floor. This commit sets the floor at 0.17.0
([telemetry_emitter.py#L38-L42](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L38-L42),
[minimum_emitter_version.json#L2-L2](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/minimum_emitter_version.json#L2-L2)).

The driver checks the emitter at the end of its commit check, before it creates a worktree
([route_a.sh#L439-L439](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L439-L439),
[#L442-L460](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L442-L460)).
`check_emitter.py` repeats the release's checks against the commit's minimum without importing `microcosm`
([check_emitter.py#L1-L24](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_emitter.py#L1-L24)).
For an older emitter, it reports
([check_emitter.py#L141-L146](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_emitter.py#L141-L146)):

```
microcosm-emitter {version} at {command} is older than the commit's floor {floor} (uv tool install --upgrade 'microcosm-emitter>={floor}', or point {COMMAND_VARIABLE} at a newer one)
```

With `MICROCOSM_TELEMETRY_REQUIRED=1`, the check reports that problem as a blocker, adding that the release would stop
before any work, and the run stops with `commit blockers (see above)`
([check_emitter.py#L179-L183](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_emitter.py#L179-L183),
[route_a.sh#L737-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L737-L737)).
Unset or `0`, the check reports a note, and the release runs without collector telemetry or staging hand-overs
([check_emitter.py#L184-L187](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_emitter.py#L184-L187)).
`--resolve` logs the blocker and still exits 0 when the inputs pass
([route_a.sh#L685-L690](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L685-L690)).

The driver exports `MICROCOSM_TELEMETRY_REQUIRED` and `MICROCOSM_EMITTER_COMMAND` when the settings file sets them,
so the check and the stages see the same values
([route_a.sh#L116-L119](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L116-L119)).
The supervisor passes the caller's environment through to each stage
([supervise.py#L84-L85](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/supervise.py#L84-L85)).
The template leaves the requirement commented out and says PolicyEngine builds set it to `1`
([route_a.env.example#L59-L65](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L59-L65)).
The module and the README both say PolicyEngine's own builds keep telemetry required
([telemetry_emitter.py#L34-L36](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L34-L36),
[README.md#L147-L149](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/README.md#L147-L149)).

The base and release processes also start their own emitters after parsing arguments. In those
stages, with the requirement on, an emitter the adapter cannot use stops the build before input work
([telemetry_emitter.py#L27-L31](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L27-L31),
[#L357-L372](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L357-L372)).
For an older emitter, the adapter raises `TelemetryRequiredError` with reason `outdated_emitter`, saying the
installed emitter
`reports version {version}, and this build needs {MINIMUM_EMITTER_VERSION} or later`
([telemetry_emitter.py#L417-L434](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L417-L434),
[#L549-L550](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L549-L550)).
A local base starts the first emitter after parsing its arguments and before reading any input
([build_us_puf_support_base.py#L8-L12](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L8-L12),
[#L973-L978](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L973-L978)).
The release tool starts its emitter once it parses its arguments. The wrapper calls the release tool,
so this also happens in the dry run when enabled
([build_us_fiscal_refresh_release.py#L17709-L17721](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17709-L17721),
[dry_run_us_release_gates.py#L256-L278](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/dry_run_us_release_gates.py#L256-L278)).
Unset or `0`, a missing, refusing or outdated emitter leaves the build running without it
([telemetry_emitter.py#L17-L18](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L17-L18)).
For an older emitter the adapter prints a warning, and the build continues without hosted telemetry or staging
hand-overs
([telemetry_emitter.py#L160-L170](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L160-L170),
[telemetry_emitter.py#L549-L560](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L549-L560)).

The failure log's update `797bbc3fa4` records that `uv tool list` on 18 November 2026 (UTC) showed
`microcosm-emitter v0.13.0` on a build Mac, and showed `v0.16.0` after an install of that version using
Python 3.14. The observer's name is unrecorded. That recorded version still fails on this pin with the
PolicyEngine telemetry setting. The commit check also reports bad version replies, relative command lookup paths
and an unusable protocol list when telemetry is required. It blocks an invalid telemetry setting or
malformed floor independently of the requirement
([check_emitter.py#L76-L155](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_emitter.py#L76-L155),
[check_emitter.py#L159-L187](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_emitter.py#L159-L187),
[us-national-build-runbook.md#L100-L105](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-national-build-runbook.md#L100-L105)).

### 10. The driver checks both worktrees and its build environment (`from the code`)

For each commit, an existing worktree must be at the expected HEAD, or the driver stops with
`$WT exists but is not at $c`. A failed detached worktree creation stops with `git worktree add $WT $c`,
and a dirty tree with `worktree $WT is dirty`
([route_a.sh#L744-L753](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L744-L753)).
`ensure_worktree` syncs a worktree without a marker with `"$UV" sync --python "$UV_SYNC_PYTHON" --all-packages --locked --extra us`
and unsets `UV_FROZEN` inside the sync
([route_a.sh#L754-L759](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L754-L759)).
It stops with `uv sync in $WT` on a sync failure or `venv in $WT lacks psutil/policyengine_us`
if the imports fail. It records the interpreter setting after both checks pass
([#L759-L761](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L759-L761)).
`UV_SYNC_PYTHON` defaults to `3.14`, because the locked torch 2.12.0 carries wheels for CPython 3.13 and 3.14 and no
source archive
([route_a.sh#L102-L104](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L102-L104),
[uv.lock#L2327-L2365](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/uv.lock#L2327-L2365)).
The driver names each worktree after the first 12 characters of its commit, so a rerun of that
commit can reuse the marker
([route_a.sh#L744-L753](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L744-L753)).
When the marker records another setting, the driver stops with
`worktree $WT was synced with --python $synced, not UV_SYNC_PYTHON=$UV_SYNC_PYTHON: set it back, or remove $marker to re-sync`
([#L762-L771](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L762-L771)).
A marker that records no setting keeps its venv, and the driver logs
`worktree $WT was synced before its interpreter was recorded; keeping its venv`
([#L766-L767](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L766-L767)).
A dirty tree after this setup stops with `worktree $WT dirty after uv sync`
([route_a.sh#L772-L775](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L772-L775)).
Once both worktrees are ready, the driver hashes the build tree's packaged crosswalk. An unreadable
file stops with `could not read $W/$CROSSWALK_REL to hash it`, and a digest that differs from
`CROSSWALK_SHA` stops with `packaged crosswalk digest in $W`. Even a build-only run requires an
executable publisher or stops with `no microcosm-publish-release-build in $W/.venv`
([route_a.sh#L776-L780](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L776-L780)).

The original failure log `7e7de1471a` records a standalone `uv sync --all-packages --locked --extra us`
that completed on 17 November 2026 (UTC) with `UV_PYTHON=3.14` and `UV_FROZEN` unset. The observer's
name is unrecorded. The driver command is in commit
[c7a5f9679](https://github.com/PolicyEngine/microcosm/blob/c7a5f96796ac6a16e7c520925e2517e9abbc8512/tools/route_a/route_a.sh#L344-L346).
Both `pyproject.toml` and `uv.lock` have changed since that run.

### 11. The input checks run again after worktree setup and the wait (`from the code`)

After worktree setup and the overnight wait, the driver repeats `verify_inputs`, unless this is
a probe or certification of an accepted build. It reports any problems and stops with
`inputs changed while waiting`
([route_a.sh#L774-L781](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L774-L781),
[route_a.sh#L792-L814](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L792-L814)).

### 12. `--rebuild` refuses to set aside a certified build (`from the code`)

After checking the inputs and waiting for the overnight chain, the driver checks for
`certify-sup/ACCEPTED`. If it exists, `--rebuild` stops with
`--rebuild: the build at ${C:0:12} is certified; build again under a fresh RUN_ROOT`.
Otherwise it waits for any live supervisors and sets aside the release and probe records
before the initial donor prefetch
([route_a.sh#L811-L814](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L811-L814),
[route_a.sh#L917-L939](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L917-L939)).

### 13. Each supervised stage can fail admission or exceed its limits (`from the code`)

Before starting a child, the driver waits for the stage's available RAM and free disk and fails at
the resource deadline. The supervisor checks both again, records `REFUSED_ADMISSION` if either is
below threshold, and the driver retries that refusal until its deadline. The template admits the
release dry run at 50 GiB available RAM and 22 GiB free disk, and the release at 50 and 45 GiB
([route_a.sh#L818-L825](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L818-L825),
[route_a.sh#L871-L894](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L871-L894),
[supervise.py#L43-L69](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/supervise.py#L43-L69),
[route_a.env.example#L74-L75](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L74-L75),
[route_a.sh#L1052-L1053](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1052-L1053),
[route_a.sh#L1071-L1074](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1071-L1074),
[route_a.sh#L1089-L1091](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1089-L1091)).

While a child runs, exceeding wall time, CPU time, RSS, supervisor-directory output or log bytes,
or staying below the disk floor for the configured interval, kills the process group. When accepting
a supervisor result, the driver requires `RESULT.json` with `"refusal": null` and a child exit code
accepted for that stage. A stage with an existing `ACCEPTED` marker can be skipped on restart. See the
Route A stage table for thresholds
([supervise.py#L124-L146](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/supervise.py#L124-L146),
[supervise.py#L164-L187](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/supervise.py#L164-L187),
[route_a.sh#L843-L864](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L843-L864),
[route_a.sh#L895-L900](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L895-L900),
[route_a.sh#L984-L989](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L984-L989),
[README.md#L301-L313](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L301-L313)).

### 14. The first donor prefetch can fail and let the base proceed (`from the code`)

After worktree setup, the second input pass and any rebuild guard, the driver calls the donor
prefetch stage if it lacks `ACCEPTED`. The first failure aborts the loop. The driver logs
`prefetch failed (see $RUN/prefetch-sup/run.log); the base proceeds and the release retries the prefetch`.
The same checks apply to the required retry after base preflight
([route_a.sh#L917-L968](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L917-L968),
  [route_a.sh#L1042-L1043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1042-L1043),
  [supervise.py#L96-L102](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/supervise.py#L96-L102)).

The driver calls the helpers in the following order.

- ASEC weeks unemployed verifies the cached or downloaded income-2022 archive `asecpub23csv.zip`.
  A bad download raises `ASEC 2023 archive download byte length mismatch` or
  `ASEC 2023 archive download SHA-256 mismatch: expected {expected_zip_sha256}, got {actual_digest}.`
  The ZIP must contain exactly one copy of the expected person member with the pinned size and CRC32.
  The helper separately refuses a cached person file with the wrong size or SHA-256 and checks the
  same pins before keeping a fresh extraction
  ([weeks_unemployed.py#L274-L336](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/weeks_unemployed.py#L274-L336),
  [weeks_unemployed.py#L343-L431](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/weeks_unemployed.py#L343-L431)).
- The SCF 2022 summary fetch uses its default cache even when the release's `--scf-summary-extract`
  points to a pinned member elsewhere. On a cache miss or mismatch, it verifies the zip before
  opening it and checks the extracted member before writing it. If it downloads the 30 November
  payload, it raises `SCF 2022 summary-extract zip failed sha-256 verification: expected {expected_zip_sha256}, got {digest}.`
  ([route_a.sh#L518-L525](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L518-L525),
  [route_a.sh#L949-L960](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L949-L960),
  [build_us_fiscal_refresh_release.py#L19238-L19242](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19238-L19242),
  [scf_wealth.py#L559-L598](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py#L559-L598)).
- The SIPP 2023 financial-asset donor must match the pinned byte count and SHA-256. A downloaded
  mismatch raises `SIPP 2023 financial-asset donor failed immutable-source verification`
  ([sipp_financial_assets.py#L308-L329](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/sipp_financial_assets.py#L308-L329)).
- The SCF 2022 full-extract helper accepts a nonempty cached member by default. On a fresh fetch it
  requires `p22i6.dta` in the archive. Both hash defaults are `None`
  ([scf_auto_loans.py#L68-L78](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_auto_loans.py#L68-L78),
  [scf_auto_loans.py#L163-L215](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_auto_loans.py#L163-L215)).
- The SIPP 2023 tip donor's downloaded payload must match the SHA-256 pin
  ([sipp_tips.py#L242-L252](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/sipp_tips.py#L242-L252)).
- The rebuilt CPS ORG donor must match the canonical content SHA-256
  ([org_wages.py#L510-L522](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/org_wages.py#L510-L522)).

### 15. The local base needs 80 GiB of available RAM (`from the code`)

The driver admits a local base only with 80 GiB of available RAM and, before any checkpoint exists, 70 GiB of
free disk, and it caps the base at 100 GiB RSS. Checkpoints lower the disk admission limit to as little as 26 GiB
([route_a.sh#L984-L999](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L984-L999)).
`wait_resources` waits up to `RESOURCE_WAIT_HOURS`, 12 by default, and then fails. It logs
the required and available RAM and disk, the wait time and any disk hint
([route_a.sh#L88-L88](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L88-L88),
[#L818-L825](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L818-L825)).
Max Ghenis's driver comment from `2d4155495f` records 44 GB of frame checkpoints from a base
measured on 16 September 2026 under policyengine-us 1.819.0. The observer's name is unrecorded
([route_a.sh#L970-L973](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L970-L973)).

The driver skips this stage when the run folder holds `base-sup/ACCEPTED`. A Modal hand-off supplies
a legacy base. The `block_v1` base uses the local stage, which passes `--location-rule block_v1` and
`--location-seed 0` in place of the legacy district draw
([route_a.sh#L487-L501](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L487-L501),
[route_a.sh#L974-L989](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L974-L989)).

### 16. The Modal alternative requires matching lineage and an unused destination (`from the code`)

The Modal hand-off writes the marker that lets the driver skip the local base
([README.md#L425-L434](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L425-L434)).
For the 2023-2025 pool, the Modal template names the registration `us-puf-support-base-income-2023-2025` and twelve
inputs, the weeks-unemployed archive among them
([us-modal-stage-route-a-rerun-base-plan.json#L1-L58](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-route-a-rerun-base-plan.json#L1-L58),
[modal_us_stage_plan.py#L1169-L1197](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/modal_us_stage_plan.py#L1169-L1197)).
Its `source.commit` holds the placeholder `PICK_MAIN_COMMIT_FOR_THE_NEXT_CERTIFIED_BUILD`, and the plan tool refuses
it with `source.commit must be a full 40-hex lowercase sha`
([plan.json#L6-L9](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-route-a-rerun-base-plan.json#L6-L9),
[modal_us_stage_plan.py#L1559-L1561](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/modal_us_stage_plan.py#L1559-L1561)).

The general hand-off requires strict `compare-lineage` before copying. The Modal run must match
a local reference, source digest included
([us-modal-stage-runbook.md#L1471-L1495](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1471-L1495)).
The committed reference records a local run of the tool `us-puf-support-base` at an older commit
([reference#L4-L6](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-route-a-base-local-reference.json#L4-L6),
[#L216-L216](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-route-a-base-local-reference.json#L216-L216);
[README.md#L441-L446](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L441-L446)).
`compare-lineage` reports a receipt whose tool or commit differs from the reference's
([modal_us_stage_plan.py#L4264-L4274](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/modal_us_stage_plan.py#L4264-L4274)),
so a Modal base at the pinned commit needs a local reference made at that commit first.
`make_local_reference.py` makes one from a filled Route A base plan and the checkpoint directory of a local run that
completed stages 000 and 001 and no others
([make_local_reference.py#L118-L129](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/make_local_reference.py#L118-L129)).
It refuses an input of that run whose file name or digest differs from the plan's
([#L186-L192](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/make_local_reference.py#L186-L192)).
The Modal template pins the published run's feed, `b8543739…`, as the base's ledger facts
([plan.json#L51-L54](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-route-a-rerun-base-plan.json#L51-L54)).
A local run on the feed from the commit check fails that check until the run and the plan name the same feed.
The driver hands the base `BASE_LEDGER_FACTS`, which defaults to `FEED`, so a settings file can set it and
`BASE_LEDGER_FACTS_SHA` to the published run's feed and digest while the release reads main's
([route_a.sh#L145-L148](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L145-L148),
[#L497-L500](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L497-L500)).

The hand-off exits 1 if `$RUN/base-sup` or `$RUN/base-out` exists or is a dangling symlink. It then runs the
strict comparison, copies the files and verifies them against the receipt before it writes `base.sha256`
and writes `ACCEPTED` last
([us-modal-stage-runbook.md#L1550-L1562](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1550-L1562),
[us-modal-stage-runbook.md#L1566-L1603](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1566-L1603)).

For the October rerun, the runbook specifies a narrow exception for stage 001. Its
`lineage_class_check.py` exits 1 on any differing column other than `person.pre_subsidy_rent`,
even inside its 1e-12 relative tolerance
([us-route-a-rerun-20261018.md#L109-L121](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-route-a-rerun-20261018.md#L109-L121),
[us-route-a-rerun-20261018.md#L516-L536](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-route-a-rerun-20261018.md#L516-L536),
[lineage_class_check.py#L27-L28](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/lineage_class_check.py#L27-L28),
[lineage_class_check.py#L112-L138](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/lineage_class_check.py#L112-L138)).

Max Ghenis recorded a standalone macOS `cp` probe for 18 November 2026 (UTC) in `66c80866a1`.
The observer is unrecorded. In that probe, `cp -p` given a directory operand without `-R`
printed `cp: <directory> is a directory (not copied).` and exited 1. Patch `9f48a99702`,
merged as `402c3587df` in [#1677](https://github.com/PolicyEngine/microcosm/pull/1677), made the copy recursive in both runbooks. The general
hand-off now uses `cp -pR` for `gate_battery_shadow/`. The October rerun runbook now
specifies `cp -pRc` and records that the 18 October start did not happen
([us-modal-stage-runbook.md#L1580-L1586](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1580-L1586),
[us-route-a-rerun-20261018.md#L12-L16](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-route-a-rerun-20261018.md#L12-L16),
[us-route-a-rerun-20261018.md#L474-L481](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-route-a-rerun-20261018.md#L474-L481)).

### 17. The staged base can fail at ASEC verification, checkpoint setup, step hand-off or a stage gate (`from the code`)

After the driver's two input passes (gates 2 and 11) and its attempt to start the emitter, the local
base checks
that its CLI ASEC pins match the canonical digests and rehashes the pinned files before opening
the checkpoint context. A missing file or digest mismatch stops the base
([route_a.sh#L989-L992](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L989-L992),
[build_us_puf_support_base.py#L807-L860](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L807-L860),
[build_us_puf_support_base.py#L922-L959](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L922-L959),
[build_us_puf_support_base.py#L973-L986](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L973-L986),
[build_us_puf_support_base.py#L1029-L1053](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1029-L1053)).

The base parent opens the locked checkpoint context before it starts a step. A changed BLAS library
or thread count changes that context, so a resume can refuse even with the same arguments. The
QRF fit and predict worker counts are exempt from this comparison
([build_us_puf_support_base.py#L1051-L1064](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1051-L1064),
[build_us_puf_support_base.py#L1657-L1698](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1657-L1698),
[build_us_puf_support_base.py#L1722-L1743](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1722-L1743),
[outer_stage_runtime.py#L279-L292](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/outer_stage_runtime.py#L279-L292)).

The staged base locks its run config in the checkpoint directory before it builds the shadow, and with the switch
`off` the tool adds `gate_battery_shadow: off` to that config
([build_us_puf_support_base.py#L1051-L1071](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1051-L1071),
[#L1801-L1807](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1801-L1807)).
The stage runtime refuses a resume there that changes the switch, either way, with
`outer-stage run_config differs from the locked run context; start a new checkpoint directory for changed build inputs.`
([outer_stage_runtime.py#L252-L256](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/outer_stage_runtime.py#L252-L256),
[#L279-L292](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/outer_stage_runtime.py#L279-L292)).
The driver keeps those checkpoints in `$RUN/base-checkpoints`, inside the run folder for its commit
([route_a.sh#L739-L739](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L739-L739),
[#L981-L981](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L981-L981)).
To turn the shadow off for an unfinished base, use a new `RUN_ROOT` or move `$RUN/base-checkpoints` aside. The base starts over
([route_a.sh#L985-L985](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L985-L985),
[outer_stage_runtime.py#L257-L264](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/outer_stage_runtime.py#L257-L264)).
The driver sources its settings and exports the emitter and post-export worker settings. A stage sees `MICROCOSM_US_GATE_SHADOW` only when the
run's environment or an `export` line in the settings file carries it
([route_a.sh#L60-L62](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L60-L62),
[#L116-L121](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L116-L121),
[supervise.py#L84-L85](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/supervise.py#L84-L85)).

Main includes [#1635](https://github.com/PolicyEngine/microcosm/pull/1635), which runs each US gate's
`us/gates.json` entry in shadow beside today's gate. Every real run arms it unless `MICROCOSM_US_GATE_SHADOW=off`
([gate_shadow.py#L43-L46](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L43-L46),
[#L115-L125](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L115-L125)).

The driver runs the base with `--stage all --checkpoint-dir`
([route_a.sh#L989-L990](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L989-L990)),
so the base tool builds the parent's shadow before the first step starts. Each step builds its own
([build_us_puf_support_base.py#L987-L1028](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L987-L1028),
[#L1051-L1071](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1051-L1071),
[#L1457-L1462](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1457-L1462)).
A fault in a stage's setup fails that stage, and the parent stops with
`Checkpointed stage {stage!r} failed with exit code {completed.returncode}.`
([#L1096-L1105](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1096-L1105)).

Some steps now share a process. The parent rejects an out-of-order or malformed step report, or
a child that exits cleanly without reporting every step. A child refuses an invalid report pipe.
A step taking a frame in memory rejects values whose types would change when read back from
its predecessor's checkpoint
([build_us_puf_support_base.py#L1075-L1105](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1075-L1105),
[build_us_puf_support_base.py#L1184-L1210](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1184-L1210),
[build_us_puf_support_base.py#L1245-L1280](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1245-L1280),
[build_us_puf_support_base.py#L1312-L1361](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1312-L1361),
[build_us_puf_support_base.py#L3330-L3346](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L3330-L3346),
[build_us_puf_support_base.py#L3368-L3409](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L3368-L3409)).

In source construction, the local base refuses a missing or mismatched ASEC digest in the source
receipt. Re-entering the completed named stage checks the saved receipt. Route A's `--stage all`
resume skips completed source construction
([build_us_puf_support_base.py#L875-L909](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L875-L909),
[build_us_puf_support_base.py#L1062-L1067](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1062-L1067),
[build_us_puf_support_base.py#L3425-L3437](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L3425-L3437),
[build_us_puf_support_base.py#L5006-L5043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L5006-L5043)).
During fresh source construction, the base then calls the same weeks-unemployed fetch helper and
can repeat the first prefetch's archive or person-member failure. The driver passes no source path
for this income-2022 sidecar
([route_a.sh#L961-L966](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L961-L966),
  [route_a.sh#L974-L980](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L974-L980),
  [build_us_puf_support_base.py#L3601-L3609](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L3601-L3609)).

The staged build then stops on a failed check in this order
([build_us_puf_support_base.py#L265-L290](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L265-L290)).

- Pre-clone enrichment refuses failing relationship, SPM independence role, Medicare take-up,
  housing, eligibility, pregnancy, WIC-claim or ESI-premium signals. If housing initially fails,
  it needs the pinned ACS donor and refuses if the restored signal still fails
  ([build_us_puf_support_base.py#L3831-L3925](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L3831-L3925),
  [build_us_puf_support_base.py#L3967-L4007](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L3967-L4007)).
- QRF finalization exits on `Weights audit failed:` when the QRF weight audit fails. The next
  tail transfer refuses when the resulting PUF capital-gains positive mass fails to exceed the
  declared five-times target
  ([build_us_puf_support_base.py#L4066-L4073](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L4066-L4073),
  [build_us_puf_support_base.py#L4096-L4110](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L4096-L4110)).
- Post-clone checks stop on failed WIC-claim and Medicare take-up signals, then prior-year income
  and its source reconciliation, housing, QBI, farm business income, domestic production ALD,
  child support, disability benefits and workers' compensation
  ([build_us_puf_support_base.py#L4346-L4457](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L4346-L4457)).
- The weeks-unemployed stage refuses if its source SHA-256 differs from the pre-clone receipt. It
  then checks weeks unemployed, educator expenses, Form 4952 election, SALT refund income and
  capital-gain details. Subsequent stages refuse failed childcare, adult care, energy subsidy,
  alimony, casualty loss, miscellaneous itemized, retirement contribution and distribution,
  education or ESI-premium signals
  ([build_us_puf_support_base.py#L4458-L4635](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L4458-L4635)).
- Legacy block-ladder assignment refuses a failing geography-ladder gate unless expressly
  allowed. Final export requires every named signal result in the staged summary and raises
  `Staged summary is missing signal gate(s): {missing_signals}.` if any are absent
  ([build_us_puf_support_base.py#L4683-L4709](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L4683-L4709),
  [build_us_puf_support_base.py#L4804-L4841](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L4804-L4841)).

On a verdict difference, today's gates set the build's exit: when a tool finishes, the shadow writes its comparison
file and then prints each difference under
`warning: US gate battery shadow for scope {scope!r} disagrees with today's gates`
([#L11-L18](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L11-L18),
[#L372-L393](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L372-L393),
[#L1013-L1043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L1013-L1043)).
The shadow records a fault in its own evaluation, or in clearing an earlier run's files, as a shadow error, and it
warns when it cannot write its comparison
([#L504-L516](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L504-L516),
[#L613-L622](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L613-L622),
[#L1020-L1034](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L1020-L1034)).

The base writes `<out>/gate_battery_shadow/us_base.gate_battery_shadow_comparison.json`
([build_us_puf_support_base.py#L1386-L1397](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1386-L1397),
[gate_shadow.py#L128-L137](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L128-L137)).
Its `verdict_difference` turns true on any difference that no threshold override explains and on any shadow error
([#L1157-L1161](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L1157-L1161),
[#L1199-L1200](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L1199-L1200)),
and the supervisor sends a stage's stderr, the warning included, to that stage's `run.log`
([supervise.py#L96-L102](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/supervise.py#L96-L102)).
When the shadow of a finished run cannot write its comparison, it prints `could not write {self._comparison_path}:` and then each
difference under a warning that says `its comparison could not be written to {path}`
([gate_shadow.py#L1020-L1043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L1020-L1043),
[#L372-L393](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L372-L393)).
After that write fault, the differences appear only in the stage's `run.log`.
The shadow pairs today's `not_run`
with the battery's `evidence_absent` as a match, so the comparison lists an entry today's code skipped as matching,
with `not_run` in its `legacy.status`
([#L230-L236](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L230-L236),
[#L268-L270](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L268-L270),
[#L746-L758](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L746-L758)).

### 18. An accepted base needs an H5 and a valid digest (`from the code`)

After accepting or skipping the base stage, the driver refuses with
`base stage accepted but $BASE_H5 is missing` if no H5 exists. It reuses a current digest file.
If no digest file exists or the H5 is newer, it hashes the H5 and stops with
`could not read $BASE_H5 to hash it` on a read failure. If the digest file's first 64 characters
are empty or fail the lowercase SHA-256 format, the driver refuses with
`$RUN/base.sha256 holds no sha256; delete it and rerun`. The Modal hand-off
hashes the H5 inside an `echo` argument, so an empty hash can reach that last check if the driver
keeps the digest file
([route_a.sh#L984-L1008](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L984-L1008),
[us-modal-stage-runbook.md#L1585-L1588](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1585-L1588),
[us-modal-stage-runbook.md#L1607-L1615](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1607-L1615)).
After obtaining the digest, the driver removes frame checkpoints if `PRUNE_BASE_CHECKPOINTS=1`,
which the template sets
([route_a.sh#L1009-L1012](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1009-L1012),
[route_a.env.example#L42-L42](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L42-L42)).

### 19. The base preflight can stop the driver on exit 1 (`from the code`)

The driver runs `tools/preflight_us_release_gates.py` on the base with `--ledger-facts "$FEED"`, and it accepts exit 0
(clean) or 2 (at risk). It also accepts 1 with `RELEASE_DESPITE_PREFLIGHT_FAIL=1`
([route_a.sh#L1017-L1034](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1017-L1034)).

If `PREFLIGHT_NEW_LINEAGE_ARGS` is empty, the driver sets its blocked flag and writes
`preflight-base.BLOCKED` here. It permits the release, then later uses the flag when deciding
whether to exit 4
([route_a.sh#L1020-L1023](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1020-L1023),
[route_a.sh#L1192-L1201](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1192-L1201),
[route_a.sh#L1224-L1259](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1224-L1259),
[route_a.sh#L1293-L1298](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1293-L1298)).

The export input-mass reference is first checked for failed-build provenance, before the base
preflight loads it. An unfinished or failed source build triggers `parser.error` and exits 2,
which the driver accepts at base preflight. The release parser checks the reference again
([preflight_us_release_gates.py#L450-L466](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L450-L466),
[route_a.sh#L1027-L1033](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1027-L1033),
[build_us_fiscal_refresh_release.py#L2179-L2199](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2179-L2199)).

The release writes `build_incomplete.json` before writing build artifacts and removes it once
`build_record.json` is written. The reference check walks up from the candidate file. It finds an
unfinished build when it finds the marker without the record. It also rejects unreadable records,
recorded release-gate failures, current certification failures without certification, and recorded
failed-build weight evidence. An evidence-certified build passes this particular check
([build_us_fiscal_refresh_release.py#L2734-L2735](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2734-L2735),
[build_us_fiscal_refresh_release.py#L2775-L2806](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2775-L2806),
[build_us_fiscal_refresh_release.py#L2843-L2898](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2843-L2898),
[build_us_fiscal_refresh_release.py#L18094-L18103](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18094-L18103),
[build_us_fiscal_refresh_release.py#L21531-L21535](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21531-L21535),
[build_us_fiscal_refresh_release.py#L21602-L21604](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21602-L21604)).

When base preflight runs, it authenticates an identified pool against its manifest before
checking the capital-gains tail. It rejects terminal pool gate failures by default, and its
generic H5 loader rejects denied digests. The release dry run and real release repeat
these checks (step 22)
([release_gate_preflight.py#L1027-L1043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L1027-L1043),
[#L1223-L1259](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L1223-L1259),
[h5_io.py#L2841-L2865](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/h5_io.py#L2841-L2865),
[l0_refit_export.py#L501-L513](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/l0_refit_export.py#L501-L513)).

Under `--new-lineage`, the preflight skips selection carry-over and records a `FAIL` when the
base carries no usable materialized PUF capital-gains own-tail
([release_gate_preflight.py#L458-L485](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L458-L485),
[release_gate_preflight.py#L1035-L1043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L1035-L1043)).
Given `--ledger-facts`, its zero-support preview compiles the full fiscal-target registry with
age targets and defaults to the packaged crosswalk. It records `FAIL` for any statically checkable
positive target with no support records or an absolute base-weight estimate at or below `1e-9`
([release_gate_preflight.py#L924-L977](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L924-L977),
[#L1063-L1074](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L1063-L1074),
[#L157-L160](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L157-L160),
[#L549-L598](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L549-L598)).
With a reference H5, the export-mass check reports `AT_RISK` when a checked column's mass is
out of band at base weights. Next come smoke-support and SPM composition. When composition can
be evaluated, any unit without a classified adult triggers `FAIL`. A report with any `FAIL` exits 1
([release_gate_preflight.py#L667-L707](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L667-L707),
[#L1088-L1171](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L1088-L1171),
[spm_composition.py#L397-L402](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/spm_composition.py#L397-L402),
[#L431-L462](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/spm_composition.py#L431-L462),
[release_gate_preflight.py#L211-L218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L211-L218),
[route_a.sh#L1027-L1033](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1027-L1033)).
The release applies Medicaid enrollment substitutions and narrows calibration to `national_state`
under the template
([build_us_fiscal_refresh_release.py#L17968-L18011](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17968-L18011),
[build_us_fiscal_refresh_release.py#L18070-L18078](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18070-L18078),
[route_a.env.example#L91-L95](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L91-L95)).
Claude recorded the release-style compile for the 3 November 2026 feed re-pin in `c624e6fe50`.
The observer is unrecorded. The compile gave 33,250 targets with 6,102 on the `national_state` surface
([us-chronicle-feed-repin.md#L140-L140](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-chronicle-feed-repin.md#L140-L140),
[us-chronicle-feed-repin.md#L170-L186](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-chronicle-feed-repin.md#L170-L186)).

Max Ghenis recorded the 17 November 2026 (UTC) standalone offline preflight in `7e7de1471a`
and clarified its measurements in `bc0a8ed704`. The observer is unrecorded. The preflight ran at
[c7a5f9679](https://github.com/PolicyEngine/microcosm/commit/c7a5f96796ac6a16e7c520925e2517e9abbc8512), on an
existing base built at 9434c504b, with `--new-lineage`. It exited 2, which the driver accepts. It skipped
selection carry-over and passed its capital-gains tail, smoke-support and SPM composition checks. Its zero-support
preview could statically check none of the 33,193 positive targets, so it passed without grading any. Its
export-mass check found two columns under their bands at base weights.
`partnership_income` held $394.2 billion against a band of $423.9 billion to $1,271.6 billion, and
`social_security_survivors` held $67.8 billion against $80.5 billion to $241.5 billion. The preflight asks whether calibration targets each column. That run measured both at base weights.
That base pooled income years 2022-2024
([route_a.sh at 9434c504b#L524-L524](https://github.com/PolicyEngine/microcosm/blob/9434c504ba2a5723ea4a88feab57ef67000ad9dc/tools/route_a/route_a.sh#L524-L524)),
and a base at the pinned commit pools 2023-2025
([route_a.sh#L991-L995](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L991-L995)).

### 20. The required donor prefetch retry can stop the release (`from the code`)

After base preflight, the driver checks the release arguments again. If the initial prefetch left
no `ACCEPTED` marker, it now requires that stage to pass. The same ordered donor checks run on a
retry. The driver sets an unsuccessful prior attempt aside before relaunching and stops if the
required stage fails
([route_a.sh#L1042-L1043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1042-L1043),
[route_a.sh#L875-L900](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L875-L900),
[route_a.sh#L949-L968](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L949-L968)).

### 21. The driver prepares and launches the release-gate dry run (`from the code`)

For a pending release the driver writes its config and refuses if it cannot digest the release
inputs. With `ROUTE_A_DRY_RUN=1` it also requires a settings digest that includes the input digest.
Changed settings invalidate a previous dry run's acceptance
([route_a.sh#L575-L617](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L575-L617),
[route_a.sh#L1046-L1073](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1046-L1073)).
With staging on, the dry run, release and certification launchers exit 1 if credential lookup fails
or returns empty
([route_a.sh#L508-L515](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L508-L515),
[route_a.sh#L534-L541](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L534-L541),
[route_a.sh#L556-L572](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L556-L572),
[with_hf_token.sh#L6-L16](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/with_hf_token.sh#L6-L16)).

The wrapper reads the pending release config. A wrapper parser error on malformed config or argv
can exit 2 before `release.main`, and the driver accepts that code. Once the wrapper calls
`release.main`, it converts a `SystemExit` without a report to 64. The release tool runs the input
and pre-solve checks below, then grades the registers and other base-computable gates at base
weights
([dry_run_us_release_gates.py#L175-L187](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/dry_run_us_release_gates.py#L175-L187),
[dry_run_us_release_gates.py#L224-L254](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/dry_run_us_release_gates.py#L224-L254),
[dry_run_us_release_gates.py#L256-L278](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/dry_run_us_release_gates.py#L256-L278),
[route_a.sh#L1071-L1077](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1071-L1077)).

### 22. The release tool can refuse before calibration (`from the code`)

These checks run first in the default release-gate dry run and run again when the release starts.
The release parser refuses a base input-mass reference, export input-mass reference or incumbent
diagnostics from a failed or unfinished build. It also refuses a failed build's `--base-h5` if no
separate export input-mass reference is supplied, since the base would be the comparison reference.
This parser runs inside the dry-run wrapper's call to the release tool
([build_us_fiscal_refresh_release.py#L2179-L2199](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2179-L2199),
[build_us_fiscal_refresh_release.py#L2722-L2726](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2722-L2726),
[dry_run_us_release_gates.py#L265-L278](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/dry_run_us_release_gates.py#L265-L278)).

Before it loads the base, the tool refuses `--out` if either tier has a certified release there.
On the later real-build pass, it also refuses a dirty checkout, packages loaded from another
checkout, or a `build_record.json` recording a finished build awaiting certification. The checkout
and package checks run before the output checks. The awaiting-certification error names the
certification command or the code for that record's schema and says to choose a new `--out`. The
driver gives each new attempt a fresh build ID and output directory
([build_us_fiscal_refresh_release.py#L17726-L17753](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17726-L17753),
[build_us_fiscal_refresh_release.py#L3688-L3700](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L3688-L3700),
[build_us_fiscal_refresh_release.py#L2585-L2649](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2585-L2649),
[build_us_fiscal_refresh_release.py#L14480-L14490](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L14480-L14490),
[route_a.sh#L1046-L1052](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1046-L1052)).

As at base preflight, the tool authenticates an identified base pool against its manifest and
rejects a pool with terminal gate failures by default. For a generic H5 it hashes the file and
refuses a denied digest even with the pool identity stripped. After these checks and release ID
validation, it starts the release shadow before its first shadowed gate unless
`MICROCOSM_US_GATE_SHADOW=off`. A setup fault propagates. The comparison is
`us_national.gate_battery_shadow_comparison.json` under `<out>/gate_battery_shadow/`, or under
`release-dry-run.gate_battery_shadow/` beside the dry-run report. A wiring fault during shadow
completion can also stop the tool. A completed shadow reports verdict differences as warnings
([build_us_fiscal_refresh_release.py#L2313-L2345](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2313-L2345),
[build_us_fiscal_refresh_release.py#L17799-L17832](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17799-L17832),
[build_us_fiscal_refresh_release.py#L17230-L17242](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17230-L17242),
[build_us_fiscal_refresh_release.py#L17261-L17291](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17261-L17291),
[build_us_fiscal_refresh_release.py#L17404-L17446](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17404-L17446),
[gate_shadow.py#L115-L137](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L115-L137),
[gate_shadow.py#L1035-L1043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L1035-L1043)).

The shared checks continue in this order. Each failed check below raises unless the text says
the tool carries it forward.

- The H5 must pin the release's congressional-district crosswalk SHA-256 and current target
  vintage, and have a household CD GEOID lookup with positive values. A located base must
  carry all its household-location attributes
  ([build_us_fiscal_refresh_release.py#L2024-L2030](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2024-L2030),
  [build_us_fiscal_refresh_release.py#L17840-L17865](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17840-L17865),
  [build_us_fiscal_refresh_release.py#L3825-L3873](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L3825-L3873),
  [build_us_fiscal_refresh_release.py#L3981-L4004](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L3981-L4004)).
- The validation registry must match the live engine and cover the provision-critical input leaves
  through source stages or reviewed gaps. The release input-coverage manifest must match the pinned
  eCPS surface, retain the hard SSI asset requirements and name only live input leaves. The
  register-consistency gate refuses columns required by one register and excused by another.
  The take-up contract must match the installed engine's entities, defaults and classes, and its
  treatments must agree with those classes
  ([build_us_fiscal_refresh_release.py#L17866-L17892](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17866-L17892),
  [build_us_fiscal_refresh_release.py#L17899-L17941](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17899-L17941)).
- The ledger must match its facts and manifest pins, and the pinned feed must carry exactly its
  declared row-schema versions. The ESI stage's BEA B4923C anchor must match the Chronicle feed
  on the default path. The tool compiles targets, applies the Medicaid enrollment
  substitutions, and checks that the full parity surface includes required eCPS target families
  or reviewed exclusions. It resolves SSI age-band targets and rejects a supplied prior basis
  with a missing or mismatched digest, unreadable or invalid diagnostics, incompatible band targets
  or infeasible enforced bands. Target-profile coverage then checks the required coverage profile
  on the full registry before the target surface narrows calibration
  ([build_us_fiscal_refresh_release.py#L17942-L17967](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17942-L17967),
  [build_us_fiscal_refresh_release.py#L17602-L17656](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17602-L17656),
  [build_us_fiscal_refresh_release.py#L17968-L18036](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17968-L18036),
  [build_us_fiscal_refresh_release.py#L18037-L18078](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18037-L18078),
  [build_us_fiscal_refresh_release.py#L11566-L11634](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L11566-L11634)).
- The base must carry PUF capital-gains own-tail provenance with unique donor IDs. The restored
  weeks-unemployed input must pass its signal check. The weighted person population must be
  finite and within 25% of the Census benchmark
  ([build_us_fiscal_refresh_release.py#L18131-L18198](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18131-L18198),
  [build_us_fiscal_refresh_release.py#L17342-L17363](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17342-L17363),
  [puf_capital_gains_tail.py#L466-L519](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/puf_capital_gains_tail.py#L466-L519),
  [build_us_fiscal_refresh_release.py#L18337-L18362](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18337-L18362),
  [build_us_fiscal_refresh_release.py#L11292-L11332](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L11292-L11332),
  [build_us_fiscal_refresh_release.py#L810-L811](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L810-L811)).
- Source-signal refusals start with `Release gates failed:`. Each name below is followed by
  `signal failed:` unless the prefix is given in full. In run order they are `QBI-input`,
  `Farm-business-income`, `Domestic-production-ALD`, `Child-support input`,
  `Disability-benefits input`, `Workers-compensation input`, `Educator-expense input`,
  `Form 4952 election`, `SALT-refund-income`, `Capital-gain details`, `Childcare-input`,
  `Energy-subsidy`, `Alimony-input`, `Casualty-loss`, `Miscellaneous-itemized`,
  `Retirement-contribution`, `Immigration composition failed:`, `Take-up`, `Hours-worked`,
  `SNAP take-up`, `Relationship-input`, `SPM independence role`, `Medicare take-up input`,
  `Prior-year-income` and `Housing/tenure input`. The tool carries
  `Retirement-distribution signal failed:` forward to the report or terminal batch. The next
  checks raise with `Eligibility-inputs`, `Education-input`, `Pregnancy`,
  `Reported-coverage vintage`, `WIC-claim input` or `SNAP discretionary-exemption` followed
  by `signal failed:`
  ([build_us_fiscal_refresh_release.py#L18363-L18676](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18363-L18676),
  [build_us_fiscal_refresh_release.py#L18677-L18969](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18677-L18969),
  [build_us_fiscal_refresh_release.py#L18989-L19015](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18989-L19015),
  [build_us_fiscal_refresh_release.py#L19027-L19200](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19027-L19200)).
- `SCF-wealth signal failed:` covers missing or constant financial assets or net worth,
  nonfinite net worth, out-of-band asset nonzero shares or net-worth nonzero, positive or negative
  shares, and missing, unverifiable or inconsistent SIPP/SCF blend evidence. The next prefixes
  use `signal failed:` after `SSI disability-criteria` and `SIPP Head Start`, then
  `SSI take-up failed:`. The sequence continues with `signal failed:` after `SCF auto-loan`,
  `SIPP-vehicle`, `Voluntary-filing`, `SIPP-tip`, `CPS ORG/FLSA` and `Health input`, then
  `Medicaid take-up failed:` and `SNAP state take-up failed:`. The last two use
  `signal failed:` after `Other-health-insurance premium` and, by default, `ESI premium`
  ([build_us_fiscal_refresh_release.py#L19238-L19292](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19238-L19292),
  [scf_wealth.py#L1346-L1545](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py#L1346-L1545),
  [build_us_fiscal_refresh_release.py#L19304-L19368](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19304-L19368),
  [build_us_fiscal_refresh_release.py#L19409-L19435](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19409-L19435),
  [build_us_fiscal_refresh_release.py#L19463-L19498](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19463-L19498),
  [build_us_fiscal_refresh_release.py#L19527-L19630](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19527-L19630),
  [build_us_fiscal_refresh_release.py#L19645-L19849](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19645-L19849)).
- If configured, the base input-mass check compares weighted input totals against its reference.
  The degenerate-input gate rejects unexcused columns with no observed values or only the
  engine default, and stale exclusions for columns that now carry signal. The eCPS parity gate
  checks populated layers against pinned incumbent nonzero shares
  and its known-gap register. Enforced failures here go to the dry-run report or, on a real build
  with earlier terminal failures, to the terminal batch. On an otherwise-green real build they
  raise immediately
  ([build_us_fiscal_refresh_release.py#L10050-L10074](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10050-L10074),
  [build_us_fiscal_refresh_release.py#L9922-L9952](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L9922-L9952),
  [gates.py#L1252-L1283](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/gates.py#L1252-L1283),
  [build_us_fiscal_refresh_release.py#L10193-L10229](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10193-L10229),
  [build_us_fiscal_refresh_release.py#L19855-L19998](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19855-L19998),
  [build_us_fiscal_refresh_release.py#L20102-L20127](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20102-L20127),
  [build_us_fiscal_refresh_release.py#L20853-L20881](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20853-L20881)).

The default release path omits frozen selection, exact-k, the optional base input-mass reference
and SCF education debt. The SCF 2025 extracts are opt-in through `--scf-education-debt`. Its six
shadow entries for these options are recorded as `not_run` on a completed real release. The
template's export input-mass reference is used for a separate gate
([route_a.sh#L462-L477](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L462-L477),
[route_a.sh#L518-L525](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L518-L525),
[route_a.env.example#L91-L101](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L91-L101),
[build_us_fiscal_refresh_release.py#L1723-L1751](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L1723-L1751),
[build_us_fiscal_refresh_release.py#L10065-L10069](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10065-L10069),
[build_us_fiscal_refresh_release.py#L18218-L18223](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18218-L18223),
[build_us_fiscal_refresh_release.py#L19514-L19518](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19514-L19518),
[build_us_fiscal_refresh_release.py#L20283-L20288](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20283-L20288),
[build_us_fiscal_refresh_release.py#L21278-L21287](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21278-L21287)).

### 23. The QRF tail register must match the pre-calibration columns (`from the code`)

The release now decides QRF tail concentration at base weights. It reports final-weight shares
separately. A checked sparse QRF column fails if its top 100 weighted records carry over 75% of
its weighted absolute mass without an exclusion. A listed column checked at or below that share
is stale
([build_us_fiscal_refresh_release.py#L10596-L10607](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10596-L10607),
[gates.py#L3516-L3518](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/gates.py#L3516-L3518),
[gates.py#L3582-L3603](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/gates.py#L3582-L3603),
[build_us_fiscal_refresh_release.py#L10946-L10991](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10946-L10991)).

A stale or unchecked entry adds the failure prefix `QRF tail-concentration register mismatch:`
even with `--allow-qrf-tail-concentration`, a flag the driver refuses. The default dry run checks
the same register on the same weight basis and can stop first. If the build reaches its terminal
batch, it records the failure. Evidence certification refuses a register mismatch even with
an owner
([build_us_fiscal_refresh_release.py#L10800-L10886](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10800-L10886),
[build_us_fiscal_refresh_release.py#L15490-L15544](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L15490-L15544),
[build_us_fiscal_refresh_release.py#L21373-L21385](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21373-L21385),
[route_a.sh#L462-L477](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L462-L477)).

The template leaves the register unset. The published d490 register used final weights. If
supplied now, an entry can match if it excludes a concentrated column on the current base,
be stale if that column is checked at or below 75%, or be unchecked if the current gate never
measures it
([route_a.env.example#L96-L101](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L96-L101),
[build_us_fiscal_refresh_release.py#L10808-L10823](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10808-L10823),
[build_us_fiscal_refresh_release.py#L10976-L10985](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10976-L10985),
[README.md#L210-L219](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L210-L219)).

At the stop point before target materialization, the dry-run report grades the staged frame.
After its pre-solve battery and QRF check, it grades export mass, degenerate inputs, eCPS parity,
input coverage, export signal rechecks, stored inputs, SPM composition and zero support in that
order. Its certain pre-solve failures include retirement-distribution failures already
destined for the terminal batch
([build_us_fiscal_refresh_release.py#L20102-L20127](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20102-L20127),
[build_us_fiscal_refresh_release.py#L15464-L15488](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L15464-L15488),
[build_us_fiscal_refresh_release.py#L15724-L15733](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L15724-L15733)).

### 24. The driver can stop after the release-gate dry run (`from the code`)

A reported pre-solve refusal or certain failure exits 1. A clean report exits 0 and an
`AT_RISK`-only report exits 2. The driver accepts 0 or 2 with no supervisor refusal. Other results
stop it before the real release
([build_us_fiscal_refresh_release.py#L17404-L17417](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17404-L17417),
[release_gate_dry_run.py#L1740-L1742](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_dry_run.py#L1740-L1742),
[release_gate_preflight.py#L211-L218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L211-L218),
[route_a.sh#L1063-L1078](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1063-L1078)).

For a pending release, the driver prepares the config and runs or reuses the enabled dry run before
checking `STOP_BEFORE_RELEASE=1`. On restart, an acceptable release `RESULT.json` leaves
`RELEASE_PENDING=0` even without an `ACCEPTED` marker. The stop branch checks that marker and can
write `release.STOPPED` and exit 0 without preparing a new config or running the dry run
([route_a.sh#L857-L864](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L857-L864),
[route_a.sh#L1046-L1055](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1046-L1055),
[route_a.sh#L1063-L1087](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1063-L1087)).
If the release still needs to run, the driver launches it and the tool repeats the shared checks
above before calibration
([route_a.sh#L1088-L1091](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1088-L1091)).

Before calibration, the real release checks the target-frame checkpoint under Route A's persistent
`$RUN/release-checkpoints` root, where the tool looks for `target_frame_checkpoint.h5` unless told
otherwise. The tool raises if an existing checkpoint has the wrong schema
or if its identity matches but its identity digest differs. A different identity triggers
rematerialization
([route_a.sh#L518-L525](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L518-L525),
[route_a.sh#L1044-L1052](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1044-L1052),
[build_us_fiscal_refresh_release.py#L20102-L20149](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20102-L20149),
[build_us_fiscal_refresh_release.py#L3350-L3378](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L3350-L3378),
[build_us_fiscal_refresh_release.py#L8732-L8751](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L8732-L8751),
[build_us_fiscal_refresh_release.py#L3587-L3628](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L3587-L3628),
[build_us_fiscal_refresh_release.py#L18091-L18093](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18091-L18093)).

Rematerialization runs in Route A's 2,000-household batches, so a national base spans more than one
batch and the batch guards are on. Before the first batch, the tool refuses a base whose group units
do not nest within households, or whose positive Medicaid claiming tax-unit IDs do not resolve within
the person's own household. Before it releases each batch's engine, it refuses a population-aggregate
variable that the engine or one of its branches computed
([route_a.env.example#L91-L95](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L91-L95),
[build_us_fiscal_refresh_release.py#L8745-L8751](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L8745-L8751),
[build_us_fiscal_refresh_release.py#L9193-L9211](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L9193-L9211),
[build_us_fiscal_refresh_release.py#L9246-L9266](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L9246-L9266),
[build_us_fiscal_refresh_release.py#L9369-L9377](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L9369-L9377),
[household_batches.py#L114-L194](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/household_batches.py#L114-L194),
[household_batches.py#L312-L339](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/household_batches.py#L312-L339)).

### 25. The release can leave a failed build or refuse its written H5 (`from the code`)

After calibration, failed final SSI take-up measurement or delivery joins the terminal batch.
The final Medicaid diagnostics add a failure when a failed SSI decision-integrity check forces
quarantine, or when evaluation crashes with earlier failures already recorded. The export-frame
signal checks can add failures for health inputs, reported-coverage vintage, other health
insurance and ESI premiums after the support changes
([build_us_fiscal_refresh_release.py#L20541-L20593](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20541-L20593),
[build_us_fiscal_refresh_release.py#L20594-L20710](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20594-L20710),
[build_us_fiscal_refresh_release.py#L11637-L11671](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L11637-L11671),
[build_us_fiscal_refresh_release.py#L20853-L20881](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20853-L20881)).

The calibration batch records dropped or skipped targets, empty diagnostics, and positive targets
whose initial and final estimates are each at most `1e-9` in absolute value. Diagnostic-only
congressional-district targets can be exempt from the dropped, skipped and zero-support checks.
It also records failures of critical target fit or national SOI Table 1.4 dollar fit, nonfinite
loss or final loss above initial loss
([build_us_fiscal_refresh_release.py#L12124-L12209](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L12124-L12209),
[build_us_fiscal_refresh_release.py#L20858-L20881](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20858-L20881)).

An unbuildable post-export scoring plan also adds a failure. The tool then checks SPM units for a
classified adult, stored columns against the installed engine and its reviewed register, and
required eCPS input columns for non-default signal. The calibrated ESI
premium anchor is red if the total misses BEA NIPA 7.8 line 17 beyond tolerance, the premium
column is absent or zero-mass, or raw ASEC coverage columns are missing. Export input mass
outside the reference tolerance and QRF concentration or register mismatches finish the batch
([build_us_fiscal_refresh_release.py#L20939-L21009](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20939-L21009),
[build_us_fiscal_refresh_release.py#L21047-L21055](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21047-L21055),
[build_us_fiscal_refresh_release.py#L21080-L21114](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21080-L21114),
[build_us_fiscal_refresh_release.py#L21138-L21177](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21138-L21177),
[build_us_fiscal_refresh_release.py#L21207-L21238](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21207-L21238),
[build_us_fiscal_refresh_release.py#L21306-L21327](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21306-L21327),
[build_us_fiscal_refresh_release.py#L21365-L21403](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21365-L21403)).

Writing the H5 applies the writer's own export contract first. It refuses forbidden, formula-owned or
unexpected columns, a column stored under both a migrated name and its current name, and values outside
an enum's domain. It then reloads the file and refuses a column missing after the reload, or one whose
dtype kind changed other than between numeric kinds
([build_us_fiscal_refresh_release.py#L21454-L21463](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21454-L21463),
[policyengine_us.py#L1177-L1216](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-frame/src/microcosm/frame/adapters/policyengine_us.py#L1177-L1216),
[policyengine_us.py#L1438-L1485](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-frame/src/microcosm/frame/adapters/policyengine_us.py#L1438-L1485)).

The stored-input integrity check requires the written H5 to be gradable against the installed
engine and register. The list of refused columns must match the pre-export verdict, or be empty
if the earlier check could not evaluate. For a located base the output attributes must match
the base's. A failure in the written H5's own checks exits 1. When the build writes its H5 and
record with only release-gate failures, it exits 3. The driver accepts the release stage's 0 or 3
and then refuses if it cannot read the release ID from `release-sup/COMMAND.json`
([build_us_fiscal_refresh_release.py#L9733-L9792](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L9733-L9792),
[build_us_fiscal_refresh_release.py#L21454-L21476](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21454-L21476),
[build_us_fiscal_refresh_release.py#L21392-L21423](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21392-L21423),
[build_us_fiscal_refresh_release.py#L15954-L15959](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L15954-L15959),
[build_us_fiscal_refresh_release.py#L21520-L21549](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21520-L21549),
[build_us_fiscal_refresh_release.py#L21602-L21618](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21602-L21618),
[build_us_fiscal_refresh_release.py#L22212-L22225](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L22212-L22225),
[build_us_fiscal_refresh_release.py#L4007-L4023](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L4007-L4023),
[build_us_fiscal_refresh_release.py#L21483-L21486](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21483-L21486),
[route_a.sh#L1089-L1094](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1089-L1094)).

A build-only rerun that finds an accepted release refuses when its recorded argv differs from the new
command or when its saved input digest differs from the one the driver computes now. The second check
includes the base, pinned release inputs and the export input-mass reference. A release with no saved
input digest skips that comparison
([route_a.sh#L589-L617](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L589-L617),
[route_a.sh#L1095-L1109](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1095-L1109)).

The driver then requires `build_record.json` in the resulting release output directory
([route_a.sh#L1110-L1129](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1110-L1129)).

### 26. The probe needs the accepted export and its reference (`from the code`)

The probe reads the export path and reference from the build record. It falls back to calibration
diagnostics on a failed build, a certification failure for that record (or one with no record digest),
or an error reading or interpreting the certification-failure register. The fallback passes a target
surface only when the record supplies one. A missing record or too few probe arguments stops the driver.
The sample and probe stages each require exit 0. The probe raises a parser error when a supplied
reference fails the build-provenance check described in step 19. For engine stages, an invalid
`MICROCOSM_POST_EXPORT_WORKERS` setting or a host that cannot admit one worker in pooled mode
stops the probe before loading the export
([probe_us_post_export.py#L3504-L3525](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/probe_us_post_export.py#L3504-L3525),
[#L3383-L3403](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/probe_us_post_export.py#L3383-L3403),
[#L3550-L3556](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/probe_us_post_export.py#L3550-L3556),
[build_us_fiscal_refresh_release.py#L7445-L7476](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L7445-L7476)).
The probe runs five configured checks on the sample:
take-up participation, reform coverage smoke, reform validation, demographics and source coverage
([route_a.sh#L619-L671](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L619-L671),
[route_a.sh#L911-L915](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L911-L915),
[route_a.sh#L1115-L1116](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1115-L1116),
[route_a.sh#L1131-L1149](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1131-L1149)).

### 27. A blocked base preflight changes the build-only exit (`from the code`)

After the probe branch, the build-only path writes `ROUTE_A_BUILT.json`. A retained build with
release-gate failures exits 3 first. Otherwise a block recorded at base preflight changes the exit
from 0 to 4
([route_a.sh#L1154-L1202](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1154-L1202)).

### 28. Certification refuses invalid records, uncovered failures or a bad worker plan (`from the code`)

The driver refuses a build that exited 3 at the certified tier. With an evidence owners file set,
it requires a readable file and hashes it. The certification tool checks the record kind, schema,
its own digest and the files it pins. It also refuses unexpected files it would read, a dirty or
incompatible checkout, a changed runtime, or a build already certified at either tier
([route_a.sh#L1203-L1218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1203-L1218),
[certify_us_national_build.py#L48-L56](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/certify_us_national_build.py#L48-L56),
[build_us_fiscal_refresh_release.py#L16460-L16508](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L16460-L16508),
[build_us_fiscal_refresh_release.py#L16747-L16800](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L16747-L16800),
[build_us_fiscal_refresh_release.py#L17017-L17055](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17017-L17055)).

The evidence tier checks the per-run owners file before the standing register. The file must be a
JSON object from failure patterns to owner issue references. The tool refuses unowned failures and
QRF register mismatches before scoring. An all-green build belongs on the certified path, and
failures in the written H5's own checks refuse at either tier. A missing release gate summary
also stops certification when the build could not produce it
([build_us_fiscal_refresh_release.py#L14308-L14334](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L14308-L14334),
[build_us_fiscal_refresh_release.py#L14337-L14392](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L14337-L14392),
[build_us_fiscal_refresh_release.py#L16805-L16822](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L16805-L16822),
[build_us_fiscal_refresh_release.py#L16976-L17016](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L16976-L17016),
[build_us_fiscal_refresh_release.py#L21721-L21731](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21721-L21731),
[build_us_fiscal_refresh_release.py#L22112-L22125](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L22112-L22125)).

Before placing the build, certification plans its post-export worker pool. An invalid
`MICROCOSM_POST_EXPORT_WORKERS` or a host whose automatic memory budget cannot fit one worker stops
the tool. The worker plan uses the build's batch size. The supervisor also applies the certify stage's
110 GiB RSS cap
([route_a.sh#L120-L121](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L120-L121),
[route_a.sh#L1211-L1218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1211-L1218),
[build_us_fiscal_refresh_release.py#L7445-L7479](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L7445-L7479),
[build_us_fiscal_refresh_release.py#L17055-L17075](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17055-L17075),
[post_export_pool.py#L623-L624](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/post_export_pool.py#L623-L624),
[post_export_pool.py#L628-L696](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/post_export_pool.py#L628-L696)).

When certification finds a failed reform-coverage smoke, source coverage, or a count-calibrated
take-up column still at its engine default, it adds the verdict to `certification_failures.json`
beside the build record. The certified tier stops and the evidence tier checks the owners. The
register tracks attempts for that record and leaves the build record intact
([build_us_fiscal_refresh_release.py#L21621-L21679](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21621-L21679),
[build_us_fiscal_refresh_release.py#L21840-L21865](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21840-L21865),
[build_us_fiscal_refresh_release.py#L22015-L22045](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L22015-L22045),
[build_us_fiscal_refresh_release.py#L22067-L22095](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L22067-L22095)).

### 29. The release and publisher preflights can stop the hand-off (`from the code`)

After certification the driver requires the release manifest for the selected tier. The release
preflight takes that manifest and accepts 0 or 2 even when `RELEASE_DESPITE_PREFLIGHT_FAIL=1`.
Under `--new-lineage` the manifest must attest `selection_source.enabled` is `false`. The
manifest's carried pool receipt must exactly match the receipt for the authenticated base: equal
receipts for an identified pool, and no receipt on either side for a generic H5
([preflight_us_release_gates.py#L101-L110](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L101-L110),
[preflight_us_release_gates.py#L220-L256](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L220-L256),
[#L474-L488](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L474-L488),
[#L515-L520](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L515-L520)).
The publisher's offline `--preflight-only` checks the release and its artifacts against the contract
for that tier. It must exit 0 for the driver to write its final hand-off
([route_a.sh#L1218-L1249](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1218-L1249),
[README.md#L281-L299](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L281-L299)).

If base preflight recorded a block, the driver marks release preflight blocked and proceeds to
publisher preflight. If that passes, it writes `ROUTE_A_BLOCKED.json` and exits 4
([route_a.sh#L1224-L1259](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1224-L1259),
[route_a.sh#L1293-L1298](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1293-L1298)).
