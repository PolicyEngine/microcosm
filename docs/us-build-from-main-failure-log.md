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
fetches refs, takes a lock, hashes the inputs, and checks the commit, its own files, the tool flags and the installed
emitter. `--resolve` (also `--dry-run`) fetches refs and performs the checks without launching a stage.
It exits 1 on a failed fetch, 2 on input problems, or 0 if the inputs pass. Read `resolve.log` for
commit blockers even after exit 0. A build exits 1 on either kind of problem
([route_a.sh#L45-L68](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L45-L68),
[route_a.sh#L677-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L677-L737)).

The driver syncs clean detached worktrees with `UV_SYNC_PYTHON=3.14` by default. It waits for the
overnight chain and checks the inputs again. It prefetches pinned donors, then builds the local base
with `--stage all` from income years 2023-2025, or takes an accepted Modal base. The template uses
`LOCATION_RULE=legacy`. `block_v1` needs a local base and a ladder with per-block PUMAs.
The base must exit 0. Its preflight uses `PREFLIGHT_NEW_LINEAGE_ARGS` (`--new-lineage` in the template)
and accepts 0 or 2. `RELEASE_DESPITE_PREFLIGHT_FAIL=1` also accepts 1 there
([route_a.sh#L744-L781](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L744-L781),
[route_a.sh#L792-L814](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L792-L814),
[route_a.sh#L941-L1007](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L941-L1007),
[route_a.sh#L1014-L1034](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1014-L1034),
[route_a.env.example#L35-L58](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L35-L58)).

The driver retries a failed prefetch before the release. It runs one command per stage. On a pending
release, `ROUTE_A_DRY_RUN=1` runs the release gates on the fresh base and accepts 0 or 2.
`STOP_BEFORE_RELEASE=1` exits 0 after preparing the release and running the dry run if enabled.
The release uses `--base-h5` with the pinned feed, SSI basis and SCF extract. The template selects dense
`national_state`, 2,000-household batches and an export input-mass reference. Staging defaults to on
for the release and certification. `ROUTE_A_STAGING=0` passes `--no-staging` to both
([route_a.sh#L504-L572](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L504-L572),
[route_a.sh#L1042-L1091](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1042-L1091),
[route_a.env.example#L74-L99](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L74-L99)).

By default the driver writes `ROUTE_A_BUILT.json` and exits 0 for a build that passed, 3 for a retained
build with release-gate failures, or 4 if the base preflight was blocked and the build passed.
`--probe` requires an accepted build, runs the post-export checks on a 5% household sample and exits 0
if both probe stages finish. `--rebuild` sets aside an uncertified build and its probe and builds a new
release on the accepted base. `--certify` (or `ROUTE_A_CERTIFY=1`) runs certification at the tier
`ROUTE_A_CERTIFY_TIER` selects (`certified` by default or `evidence`), then the release and publisher preflights. The release preflight accepts
0 or 2 and the publisher preflight requires 0. That route writes `ROUTE_A_DONE.json` on success or
`ROUTE_A_BLOCKED.json` and exits 4 when the gate preflights are blocked. The driver publishes nothing
([route_a.sh#L917-L939](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L917-L939),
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

### 2. `verify_inputs` finds an input missing from `STORAGE`, or the driver cannot read a file to hash it (`predicted`)

The driver hashes six processed inputs under `STORAGE` for a new build, a Modal base included: the three pooled ASEC
years, the PUF pair and ACS 2022
([route_a.sh#L203-L208](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L203-L208)).
When one of them sits outside that directory, `verify_inputs` records `$role missing: $path`
([route_a.sh#L250-L251](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L250-L251)),
and the run stops with `input problems (see above)`
([route_a.sh#L736-L736](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L736-L736)).
The driver checks the inputs again after it waits for the overnight chain and stops with
`inputs changed while waiting` if any fail
([route_a.sh#L811-L814](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L811-L814)).
`--resolve` exits 2 on input problems
([#L689-L689](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L689-L689)).

`sha_of` returns status 1 when `openssl` prints no digest
([route_a.sh#L228-L236](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L228-L236)),
and `verify_inputs` then records `$role could not be read to hash it: $path`
([route_a.sh#L257-L258](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L257-L258)).
On 17 November 2026 (UTC), an agent found that in macOS launchd jobs, `/usr/bin/shasum`, `/usr/bin/openssl` and `/usr/bin/python3` could
not open files on an external drive (`Operation not permitted`). `sha_of` runs the first `openssl` on `PATH`. In
those jobs a Homebrew build came first and read every input on that drive, so `--resolve` reported no input
problems. The worktree's Python read a file there that `/usr/bin/python3` could not open. The driver's README offers
two ways past. Put Homebrew's `bin` before `/usr/bin` on such a job's `PATH` or copy the inputs to the internal disk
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

The driver hashes the worktree's packaged crosswalk and the base H5 with the same `sha_of`, and it stops with
`could not read $W/$CROSSWALK_REL to hash it` or `could not read $BASE_H5 to hash it`
([route_a.sh#L777-L777](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L777-L777),
[#L1003-L1003](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1003-L1003)).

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
[education_assistance_source.py#L257-L279](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/education_assistance_source.py#L257-L279)).
The commit check refuses a commit whose `asec_sources.py` or `education_assistance_source.py` lacks one of the six
pins, and builds up to the November 2026 certified build keep the driver of their own commit
([route_a.sh#L346-L353](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L346-L353),
[#L157-L160](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L157-L160)).

On 18 November 2026 (UTC), an agent found `asecpub24csv.zip`, `asecpub25csv.zip` and `asecpub26csv.zip`
under the default `EDU` on a Mac that runs these builds. The last archive matched its pin.
The default `STORAGE` held none of `census_cps_2023.h5`, `census_cps_2024.h5`, `census_cps_2025.h5`,
`puf_2024.h5`, `puf_2015.csv` or `acs_2022.h5`. The 304,753,967-byte `census_cps_2025.h5` was in
`~/.cache/microcosm/asec/`, where an agent verified its SHA-256 on 17 November 2026 (UTC). The driver
checks the paths under `STORAGE` and `EDU`
([route_a.env.example#L16-L19](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L16-L19),
[route_a.sh#L201-L211](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L201-L211)).

The base also reads the income-2022 archive `asecpub23csv.zip` for weeks unemployed, and the driver passes no path
for it
([route_a.sh#L974-L980](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L974-L980)).
The base fetches it into `~/.cache/microcosm/cps/asec_2023`, and a download that misses its pin raises
`ASEC 2023 archive download SHA-256 mismatch: expected {expected_zip_sha256}, got {actual_digest}.`
([build_us_puf_support_base.py#L3601-L3609](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L3601-L3609),
[weeks_unemployed.py#L343-L377](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/weeks_unemployed.py#L343-L377)).
The prefetch fetches the same archive first, and a cached archive that matches the pin needs no download
([route_a.sh#L954-L957](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L954-L957),
[weeks_unemployed.py#L352-L388](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/weeks_unemployed.py#L352-L388)).

### 4. The SCF 2022 summary extract misses the pinned digest (`predicted`)

`scf_wealth.py` pins the Federal Reserve's 9 October 2026 republication of `scfp2022s.zip`, verified on
17 November 2026. The zip pin is `d4e139c69f6acf72c47512c7a204ae9a38d263781a9f0f51cdaecdf101d2d657`
and the `rscfp2022.dta` pin is `6ff73d5206ed9344a955ba66f8edee2d9f74297188f03e823346413cfacfc4e0`.
The reader identifies the member by its digest and divides its dollar columns by `4789 / 4376` to
restore 2022 dollars, leaving sentinel values alone
([scf_wealth.py#L162-L210](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py#L162-L210),
[scf_wealth.py#L601-L629](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py#L601-L629)).

The Federal Reserve's first replacement is tracked in [#1368](https://github.com/PolicyEngine/microcosm/issues/1368).
On 18 November 2026 (UTC), an agent's `curl -sI` reported 3,715,841 bytes and a last-modified date of
9 October 2026. A [comment on #1368](https://github.com/PolicyEngine/microcosm/issues/1368#issuecomment-6966217460) the same day reported
the replacement member's SHA-256 and its size of 34,487,960 bytes.

On 30 November 2026 (UTC), an agent found that the Fed served the zip with
`Last-Modified: Wed, 18 Nov 2026 15:38:13 GMT`. It was 3,668,441 bytes and hashed to
`474753142e74a474a93a46de2a3ffa3c11ba716fef6467006fe2413f31d23e79`. Its 34,487,960-byte
`rscfp2022.dta` hashed to `ab53e33ede4fed467016812f2c6dcd767c5b3838d757eca5c2818797590b174a`.
The draft that pins the 18 November file, [#1833](https://github.com/PolicyEngine/microcosm/pull/1833), has yet to merge.

`verify_inputs` checks the file named by `SCF` for 34,487,960 bytes and the pinned `6ff73d52…` digest.
The newly served member has the right size and fails the digest check. The template points `SCF` at
`~/.cache/microcosm/scf/rscfp2022.dta`. A missing file there also fails the input check
([route_a.env.example#L30-L33](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L30-L33),
[route_a.sh#L216-L218](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L216-L218),
[route_a.sh#L249-L261](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L249-L261),
[route_a.sh#L734-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L734-L737)).

The release reads `SCF` through `--scf-summary-extract`, but the driver's default prefetch calls
`fetch_scf_2022_summary_extract()` with no arguments. `--resolve` does not prefetch. A build can
pass input resolution with a pinned member at another path and still have no usable member in the
fetcher's cache. The fetch creates its cache directory if needed. It returns a matching cached
member, or reads the download into memory and checks the zip digest before opening it. With the
30 November payload it raises the message below before checking or writing the member
([route_a.sh#L518-L525](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L518-L525),
[route_a.sh#L679-L690](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L679-L690),
[route_a.sh#L946-L960](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L946-L960),
[build_us_fiscal_refresh_release.py#L19238-L19242](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19238-L19242),
[scf_wealth.py#L524-L529](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py#L524-L529),
[scf_wealth.py#L559-L598](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py#L559-L598)).

```
SCF 2022 summary-extract zip failed sha-256 verification: expected {expected_zip_sha256}, got {digest}.
```

The first failure lets the base proceed. The retry after the base preflight must pass before the
release can start. The supervisor writes the error to the stage's `run.log`. The driver moves the failed attempt
aside before it retries
([route_a.sh#L961-L968](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L961-L968),
[route_a.sh#L1042-L1043](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1042-L1043),
[route_a.sh#L871-L900](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L871-L900),
[supervise.py#L96-L102](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/supervise.py#L96-L102)).

### 5. The block location rule needs a ladder with per-block PUMAs (`from the code`)

With `LOCATION_RULE=block_v1`, `verify_inputs` opens the ladder as an NPZ and looks for `puma.npy`.
It records an input problem when the array is absent or the file cannot be opened. The driver also
checks that the base tool declares the two location flags, then passes `--location-rule block_v1` and
`--location-seed 0` in place of the legacy district draw. A Modal hand-off supplies only a legacy
base
([route_a.sh#L177-L180](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L177-L180),
[route_a.sh#L270-L294](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L270-L294),
[route_a.sh#L370-L378](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L370-L378),
[route_a.sh#L487-L501](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L487-L501),
[README.md#L186-L208](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L186-L208),
[README.md#L436-L439](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L436-L439)).

### 6. The commit must carry this driver and the tools it needs (`from the code`)

`check_commit` refuses a build commit that has no `tools/route_a` or whose listed driver and helper
files differ byte for byte from the executing checkout. It also refuses an unpushed commit, and
requires `origin/main` ancestry by default
([route_a.sh#L297-L336](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L297-L336)).

The check requires the feed-pin check and the base and release flags. It also requires the certify
tool and `_certify_parser` even for a build-only run. The flag check reports a missing certification
parser even when the selected tier adds no flags. With the dry run enabled the commit must carry
its tool, and `--probe` needs both probe tools. The SPM role check and the configured gate-preflight
commit and flag checks also report blockers before a stage starts
([route_a.sh#L365-L439](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L365-L439),
[check_flags.py#L68-L85](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_flags.py#L68-L85),
[route_a.sh#L734-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L734-L737)).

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

At the pinned commit, `us/chronicle_feed.json` pins `facts_sha256` `1d45a89c…`
([chronicle_feed.json#L14-L14](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us/chronicle_feed.json#L14-L14)),
and the packaged crosswalk hashes to `a347303f…`, so the driver refuses a run from that commit that keeps the
defaults. With the template's `FEED` and the default pins, `check_commit` records these two blockers
([route_a.sh#L337-L344](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L337-L344),
[#L354-L364](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L354-L364)):

```
us/chronicle_feed.json at $full does not pin facts_sha256 $FEED_SHA (the release tool would refuse the feed); it pins ${pinned_feed:-no readable facts_sha256}: set FEED to that feed's file, FEED_SHA to its digest and FEED_BYTES to its size
packaged CD vintage crosswalk at $full is $crosswalk, not $CROSSWALK_SHA: set CROSSWALK_SHA to it once the change is reviewed
```

The first names the feed digest the commit pins, and the second names the crosswalk's digest at the commit.
A settings file that points `FEED` at main's feed but keeps the default digest and size also fails `verify_inputs`
on that feed's size and digest
([route_a.sh#L254-L260](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L254-L260)).

For a new build the driver runs `verify_inputs` and then `check_commit`. It logs every problem before it stops
([route_a.sh#L729-L737](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L729-L737)).
A run exits on `input problems (see above)` first and on `commit blockers (see above)` next, while `--resolve` exits
2 on input problems and only logs commit blockers
([route_a.sh#L685-L690](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L685-L690)).
The 18 October rerun runbook's first script stops sooner, with
`REFUSED: main changed the release feed; review its pins/settings`
([us-route-a-rerun-20261018.md#L199-L201](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-route-a-rerun-20261018.md#L199-L201)).

### 8. An emitter older than the 0.17.0 minimum stops a run that requires telemetry (`predicted`)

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

Inside a stage, with the requirement on, an emitter the adapter cannot use stops the build before it does any work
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
After a Modal base, the release tool starts its emitter once it has parsed its arguments. This happens in
the dry run first when enabled
([build_us_fiscal_refresh_release.py#L17709-L17721](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17709-L17721)).
Unset or `0`, a missing, refusing or outdated emitter leaves the build running without it
([telemetry_emitter.py#L17-L18](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L17-L18)).
For an older emitter the adapter prints a warning, and the build continues without hosted telemetry or staging
hand-overs
([telemetry_emitter.py#L160-L170](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L160-L170),
[telemetry_emitter.py#L549-L560](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/telemetry_emitter.py#L549-L560)).

On 18 November 2026 (UTC), an agent found that `uv tool list` on a Mac that runs these builds reported `microcosm-emitter v0.13.0`.
An agent then ran `uv tool install --python 3.14 'microcosm-emitter==0.16.0'` there, and `uv tool list` reported
`microcosm-emitter v0.16.0`. That recorded version still fails on this pin with the PolicyEngine
telemetry setting. The commit check also reports bad version replies, relative command lookup paths
and an unusable protocol list when telemetry is required. It blocks an invalid telemetry setting or
malformed floor independently of the requirement
([check_emitter.py#L76-L155](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_emitter.py#L76-L155),
[check_emitter.py#L159-L187](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/check_emitter.py#L159-L187),
[us-national-build-runbook.md#L100-L105](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-national-build-runbook.md#L100-L105)).

### 9. A rerun whose worktree synced with another interpreter stops at the sync marker (`from the code`)

`ensure_worktree` syncs a fresh worktree with `"$UV" sync --python "$UV_SYNC_PYTHON" --all-packages --locked --extra us`
and unsets `UV_FROZEN` inside the sync
([route_a.sh#L754-L759](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L754-L759)).
It stops with `uv sync in $WT` when the sync fails, and after a sync that completes it records the interpreter
setting in a marker
([#L759-L761](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L759-L761)).
`UV_SYNC_PYTHON` defaults to `3.14`, because the locked torch 2.12.0 carries wheels for CPython 3.13 and 3.14 and no
source archive
([route_a.sh#L102-L104](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L102-L104),
[uv.lock#L2327-L2365](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/uv.lock#L2327-L2365)).
The driver names each worktree after the first 12 characters of its commit, so a rerun of that commit finds the
marker
([route_a.sh#L744-L753](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L744-L753)).
When the marker records another setting, the driver stops with
`worktree $WT was synced with --python $synced, not UV_SYNC_PYTHON=$UV_SYNC_PYTHON: set it back, or remove $marker to re-sync`
([#L762-L771](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L762-L771)).
A marker that records no setting keeps its venv, and the driver logs
`worktree $WT was synced before its interpreter was recorded; keeping its venv`
([#L766-L767](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L766-L767)).

On 17 November 2026 (UTC) an agent ran the sync command of commit
[c7a5f9679](https://github.com/PolicyEngine/microcosm/blob/c7a5f96796ac6a16e7c520925e2517e9abbc8512/tools/route_a/route_a.sh#L344-L346),
`uv sync --all-packages --locked --extra us`, outside the driver, with `UV_PYTHON=3.14` and without `UV_FROZEN`, and
it completed. Both `pyproject.toml` and `uv.lock` have changed since that run.

### 10. `--rebuild` refuses to set aside a certified build (`from the code`)

After checking the inputs and waiting for the overnight chain, the driver checks for
`certify-sup/ACCEPTED`. If it exists, `--rebuild` stops with
`--rebuild: the build at ${C:0:12} is certified; build again under a fresh RUN_ROOT`.
Otherwise it waits for any live supervisors and sets aside the release and probe records
before it reaches the base stage
([route_a.sh#L811-L814](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L811-L814),
[route_a.sh#L917-L939](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L917-L939)).

### 11. The base needs 80 GiB of available RAM locally, or a lineage match on Modal (`from the code`)

The driver admits a local base only with 80 GiB of available RAM and, before any checkpoint exists, 70 GiB of
free disk, and it caps the base at 100 GiB RSS. Checkpoints lower the disk admission limit to as little as 26 GiB
([route_a.sh#L984-L999](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L984-L999)).
`wait_resources` waits up to `RESOURCE_WAIT_HOURS`, 12 by default, and then fails. It logs
the required and available RAM and disk, the wait time and any disk hint
([route_a.sh#L88-L88](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L88-L88),
[#L818-L825](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L818-L825)).
The driver's comment records 44 GB of frame checkpoints from a base measured on 16 September 2026 under policyengine-us
1.819.0
([route_a.sh#L970-L973](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L970-L973)).
It removes them after hashing the base only with `PRUNE_BASE_CHECKPOINTS=1`, which the template sets
([route_a.sh#L1009-L1012](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1009-L1012),
[route_a.env.example#L42-L42](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L42-L42)).

The driver skips the base stage when the run folder holds `base-sup/ACCEPTED`
([route_a.sh#L857-L857](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L857-L857),
[#L984-L984](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L984-L984)),
which the Modal hand-off writes last
([README.md#L425-L434](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L425-L434)).
For the 2023-2025 pool, the Modal template names the registration `us-puf-support-base-income-2023-2025` and twelve
inputs, the weeks-unemployed archive among them
([us-modal-stage-route-a-rerun-base-plan.json#L1-L58](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-route-a-rerun-base-plan.json#L1-L58),
[modal_us_stage_plan.py#L1169-L1197](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/modal_us_stage_plan.py#L1169-L1197)).
Its `source.commit` holds the placeholder `PICK_MAIN_COMMIT_FOR_THE_NEXT_CERTIFIED_BUILD`, and the plan tool refuses
it with `source.commit must be a full 40-hex lowercase sha`
([plan.json#L6-L9](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-route-a-rerun-base-plan.json#L6-L9),
[modal_us_stage_plan.py#L1559-L1561](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/modal_us_stage_plan.py#L1559-L1561)).

The hand-off's `compare-lineage` requires the Modal run to match a local reference, source digest included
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
A local run on main's feed of entry 7 fails that check until the run and the plan name the same feed.
The driver hands the base `BASE_LEDGER_FACTS`, which defaults to `FEED`, so a settings file can set it and
`BASE_LEDGER_FACTS_SHA` to the published run's feed and digest while the release reads main's
([route_a.sh#L145-L148](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L145-L148),
[#L497-L500](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L497-L500)).
When the stage-001 checkpoints differ, `lineage_class_check.py` exits 1 on any differing column other than
`person.pre_subsidy_rent`, even inside its 1e-12 relative tolerance
([lineage_class_check.py#L27-L28](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/lineage_class_check.py#L27-L28),
[#L112-L122](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/lineage_class_check.py#L112-L122),
[#L138-L138](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/lineage_class_check.py#L138-L138)).

### 12. The Modal hand-off refuses an existing base destination (`from the code`)

The hand-off exits 1 if `$RUN/base-sup` or `$RUN/base-out` exists or is a dangling symlink. It checks
lineage before copying. It verifies the copies against the receipt before it writes `base.sha256`
and writes `ACCEPTED` last
([us-modal-stage-runbook.md#L1550-L1562](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1550-L1562),
[us-modal-stage-runbook.md#L1566-L1603](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1566-L1603)).

On 18 November 2026 (UTC), an agent found that macOS `cp -p` given a directory operand without
`-R` printed `cp: <directory> is a directory (not copied).` and exited 1. The current hand-off
uses `cp -pR` for the base's `gate_battery_shadow/` directory. The 18 October rerun runbook uses
`cp -pRc`. [#1677](https://github.com/PolicyEngine/microcosm/pull/1677), a draft on 18 November 2026 (UTC), made the copy recursive
in both runbooks
([us-modal-stage-runbook.md#L1580-L1586](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1580-L1586),
[us-route-a-rerun-20261018.md#L474-L481](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-route-a-rerun-20261018.md#L474-L481)).

The hand-off hashes the H5 with `shasum` inside an `echo` argument. If that hash is empty and
the driver keeps the existing digest file, the driver refuses with
`$RUN/base.sha256 holds no sha256; delete it and rerun`. The driver also refuses an accepted base
with no H5
([us-modal-stage-runbook.md#L1585-L1588](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1585-L1588),
[us-modal-stage-runbook.md#L1607-L1615](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-modal-stage-runbook.md#L1607-L1615),
[route_a.sh#L999-L1007](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L999-L1007)).

### 13. A staged base refuses checkpoint changes or an inconsistent step hand-off (`from the code`)

The base parent opens the locked checkpoint context before it starts a step. A changed BLAS library
or thread count changes that context, so a resume can refuse even with the same arguments. The
QRF fit and predict worker counts are exempt from this comparison
([build_us_puf_support_base.py#L1051-L1064](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1051-L1064),
[build_us_puf_support_base.py#L1657-L1698](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1657-L1698),
[build_us_puf_support_base.py#L1722-L1743](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1722-L1743),
[outer_stage_runtime.py#L279-L292](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/outer_stage_runtime.py#L279-L292)).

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

### 14. The gate shadow can stop a base or release as the tool starts (`from the code`)

Main includes [#1635](https://github.com/PolicyEngine/microcosm/pull/1635), which runs each US gate's
`us/gates.json` entry in shadow beside today's gate. Every real run arms it unless `MICROCOSM_US_GATE_SHADOW=off`
([gate_shadow.py#L43-L46](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L43-L46),
[#L115-L125](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/gate_shadow.py#L115-L125)).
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

A fault while a tool builds its shadow raises at the start. The release tool builds it once it has hashed its base and
named the release, before its first gate. A setup fault propagates, and a release refusal in dry-run mode becomes a dry-run failure
([build_us_fiscal_refresh_release.py#L17819-L17832](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17819-L17832),
[#L17261-L17291](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17261-L17291),
[#L17404-L17430](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17404-L17430)).
`main` also re-raises a fault in the shadow's wiring when the shadow finishes after a release, while a difference
alone raises nothing
([#L17431-L17446](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17431-L17446)).
The driver runs the base with `--stage all --checkpoint-dir`
([route_a.sh#L989-L990](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L989-L990)),
so the base tool builds the parent's shadow before the first step starts. Each step builds its own
([build_us_puf_support_base.py#L987-L1028](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L987-L1028),
[#L1051-L1071](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1051-L1071),
[#L1457-L1462](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1457-L1462)).
A fault in a stage's setup fails that stage, and the parent stops with
`Checkpointed stage {stage!r} failed with exit code {completed.returncode}.`
([#L1096-L1105](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1096-L1105)).
The base stage accepts only exit 0. The release stage accepts 0 or 3
([route_a.sh#L999-L999](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L999-L999),
[#L1089-L1091](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1089-L1091)).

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

The comparison under `<out>/gate_battery_shadow/` is `us_national.gate_battery_shadow_comparison.json`
for the release or `us_base.gate_battery_shadow_comparison.json` for the base. The release dry run instead
puts its shadow beside its report in `release-dry-run.gate_battery_shadow/`
([build_us_fiscal_refresh_release.py#L17230-L17242](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17230-L17242),
[build_us_puf_support_base.py#L1386-L1397](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_puf_support_base.py#L1386-L1397),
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
The driver refuses a selection source or `--exact-k` in `RELEASE_EXTRA_ARGS`. Its default release
settings also leave `--input-mass-reference-h5` and `--scf-education-debt` off. The template's
`--export-input-mass-reference-h5` is a separate reference used for export-mass parity. On those
settings the shadow records six `us_national` entries as `not_run`
([route_a.sh#L462-L477](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L462-L477),
[route_a.sh#L518-L525](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L518-L525),
[route_a.env.example#L91-L101](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L91-L101),
[build_us_fiscal_refresh_release.py#L10065-L10069](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L10065-L10069),
[build_us_fiscal_refresh_release.py#L18218-L18223](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L18218-L18223),
[build_us_fiscal_refresh_release.py#L19514-L19518](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L19514-L19518),
[build_us_fiscal_refresh_release.py#L20283-L20288](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L20283-L20288)).

### 15. The base preflight can stop the driver on exit 1 (`from the code`)

The driver runs `tools/preflight_us_release_gates.py` on the base with `--ledger-facts "$FEED"`, and it accepts exit 0
(clean) or 2 (at risk). It also accepts 1 with `RELEASE_DESPITE_PREFLIGHT_FAIL=1`
([route_a.sh#L1017-L1034](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1017-L1034)).
Given `--ledger-facts`, the preflight compiles the fiscal-target registry the release calibrates, with age targets
and the packaged crosswalk, and previews zero support on it beside its export-mass, smoke-support and SPM
composition checks
([preflight_us_release_gates.py#L308-L315](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L308-L315),
[#L373-L383](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L373-L383),
[release_gate_preflight.py#L943-L977](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L943-L977),
[#L1063-L1074](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/packages/microcosm-build/src/microcosm/build/us_runtime/release_gate_preflight.py#L1063-L1074)).
The feed's re-pin record lists one compile of main's feed, 33,250 targets with 6,102 on the `national_state` surface
([us-chronicle-feed-repin.md#L170-L186](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/docs/us-chronicle-feed-repin.md#L170-L186)).

On 17 November 2026 (UTC) an agent ran the preflight outside the driver, offline, at commit
[c7a5f9679](https://github.com/PolicyEngine/microcosm/commit/c7a5f96796ac6a16e7c520925e2517e9abbc8512), on an
existing base built at 9434c504b, with `--new-lineage`, and it exited 2, which the driver accepts. It skipped
selection carry-over and passed its capital-gains tail, smoke-support and SPM composition checks. Its zero-support
preview could statically check none of the 33,193 positive targets, so it passed without grading any. Its
export-mass check found two columns under their bands at base weights.
`partnership_income` held $394.2 billion against a band of $423.9 billion to $1,271.6 billion, and
`social_security_survivors` held $67.8 billion against $80.5 billion to $241.5 billion. The preflight asks whether calibration targets each column. That run measured both at base weights.
The preflight CLI has since added a check on the export input-mass reference
([preflight_us_release_gates.py#L450-L466](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L450-L466)).
 That base pooled income years 2022-2024
([route_a.sh at 9434c504b#L524-L524](https://github.com/PolicyEngine/microcosm/blob/9434c504ba2a5723ea4a88feab57ef67000ad9dc/tools/route_a/route_a.sh#L524-L524)),
and a base at the pinned commit pools 2023-2025
([route_a.sh#L991-L995](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L991-L995)).

### 16. Failed or unfinished builds cannot supply a gate reference (`from the code`)

The export input-mass preflight rejects a reference from an unfinished or failed build through
`parser.error`. That exits 2, which the driver accepts for this stage. The release parser checks
the same reference and any incumbent diagnostics it receives. It also refuses a failed build's
`--base-h5` when it would use that H5 as the comparison reference. An argparse exit without a
dry-run report becomes exit 64 in the dry-run wrapper, so the driver stops. With the dry run off, the release stage rejects the parser's
exit 2 directly
([preflight_us_release_gates.py#L450-L466](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/preflight_us_release_gates.py#L450-L466),
[route_a.sh#L1027-L1033](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1027-L1033),
[build_us_fiscal_refresh_release.py#L2179-L2199](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2179-L2199),
[build_us_fiscal_refresh_release.py#L2722-L2726](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2722-L2726),
[dry_run_us_release_gates.py#L265-L278](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/dry_run_us_release_gates.py#L265-L278),
[route_a.sh#L1089-L1091](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1089-L1091)).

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

### 17. The release-gate dry run can stop a pending release (`from the code`)

With `ROUTE_A_DRY_RUN=1`, the driver runs `dry_run_us_release_gates.py` from the pending release config.
It replays the release's input stages and pre-solve gates, then checks the registers at base weights.
A pre-solve refusal or a certain failure in the report exits 1. The driver accepts 0 or 2 and stops
on any other result, including a run that does not finish
([dry_run_us_release_gates.py#L175-L187](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/dry_run_us_release_gates.py#L175-L187),
[dry_run_us_release_gates.py#L265-L278](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/dry_run_us_release_gates.py#L265-L278),
[build_us_fiscal_refresh_release.py#L17404-L17417](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17404-L17417),
[route_a.sh#L1056-L1077](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1056-L1077)).
With staging on, the launcher also exits 1 if the credential lookup fails or returns empty.
The release and certification use that same launcher
([route_a.sh#L508-L515](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L508-L515),
[route_a.sh#L534-L541](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L534-L541),
[route_a.sh#L556-L572](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L556-L572),
[with_hf_token.sh#L6-L16](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/with_hf_token.sh#L6-L16)).

The driver refuses if it cannot digest the release inputs or the dry-run settings. The settings key
includes the input digest, so a changed command or changed file can trigger another dry run.
`STOP_BEFORE_RELEASE=1` is a deliberate exit 0. It writes `release.STOPPED` after the config and any
enabled dry run
([route_a.sh#L575-L617](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L575-L617),
[route_a.sh#L1046-L1087](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1046-L1087)).

### 18. The release refuses an output directory with an existing finished build (`from the code`)

The release tool checks `--out` for a certified release at either tier before it loads the base.
On a real build it also refuses when `build_record.json` records a finished build awaiting
certification. The error names the certification command or the code for that record's schema,
and says to choose a new `--out` for another build. The driver gives each new attempt a fresh build ID
and output directory
([build_us_fiscal_refresh_release.py#L2585-L2649](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L2585-L2649),
[build_us_fiscal_refresh_release.py#L14480-L14490](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L14480-L14490),
[build_us_fiscal_refresh_release.py#L17744-L17753](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17744-L17753),
[route_a.sh#L1046-L1052](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1046-L1052)).

A real release also refuses a dirty checkout or packages loaded from another checkout. A located base
must carry all its household-location attributes. The release checks that those attributes survive the
H5 write
([build_us_fiscal_refresh_release.py#L17726-L17732](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17726-L17732),
[build_us_fiscal_refresh_release.py#L3688-L3700](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L3688-L3700),
[build_us_fiscal_refresh_release.py#L3981-L4023](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L3981-L4023),
[build_us_fiscal_refresh_release.py#L17860-L17868](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L17860-L17868),
[build_us_fiscal_refresh_release.py#L21483-L21486](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21483-L21486)).

### 19. The QRF tail register must match the pre-calibration columns (`from the code`)

The release now decides QRF tail concentration at base weights. It reports final-weight shares
separately. A checked sparse QRF column fails if its top 100 weighted records carry over 75% of
its mass without an exclusion. A listed column at or below that share is stale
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

The template leaves the register unset. The published d490 register used final weights and would
read as stale if supplied, so it no longer points the default build to this stop
([route_a.env.example#L96-L101](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.env.example#L96-L101),
[README.md#L210-L219](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L210-L219)).

### 20. The release can leave a failed build or refuse its written H5 (`from the code`)

The terminal gate batch collects failures from calibration, SPM composition, stored inputs, input
coverage, export mass and QRF concentration. When the build writes its H5 and record with only
release-gate failures, it exits 3. A failure in the written H5's own checks exits 1. The driver accepts the release stage's 0 or 3 and requires
`build_record.json`
([build_us_fiscal_refresh_release.py#L21392-L21423](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21392-L21423),
[build_us_fiscal_refresh_release.py#L21520-L21549](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21520-L21549),
[build_us_fiscal_refresh_release.py#L21602-L21618](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L21602-L21618),
[build_us_fiscal_refresh_release.py#L22212-L22225](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/build_us_fiscal_refresh_release.py#L22212-L22225),
[route_a.sh#L1089-L1094](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1089-L1094),
[route_a.sh#L1110-L1129](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1110-L1129)).

A build-only rerun that finds an accepted release refuses when its recorded argv differs from the new
command or when its saved input digest differs from the one the driver computes now. The second check
includes the base, pinned release inputs and the export input-mass reference. A release with no saved
input digest skips that comparison
([route_a.sh#L589-L617](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L589-L617),
[route_a.sh#L1095-L1109](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1095-L1109)).

### 21. The probe needs the accepted export and its reference (`from the code`)

The probe reads the export path and reference from the build record. For a failed build, including
one with recorded certification failures for its own record, it takes calibration diagnostics and the
target surface instead of using that build directory as a reference. A missing record stops the driver. A record that yields too few probe arguments also stops it. The sample and check stages each require exit 0
([route_a.sh#L619-L671](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L619-L671),
[route_a.sh#L1115-L1116](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1115-L1116),
[route_a.sh#L1131-L1149](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1131-L1149)).

### 22. An empty new-lineage setting leaves the build blocked (`from the code`)

If `PREFLIGHT_NEW_LINEAGE_ARGS` is empty, the driver writes `preflight-base.BLOCKED` and permits the
build. A build that passes its release gates writes `ROUTE_A_BUILT.json` and exits 4 when the base
preflight was blocked. A retained build with release-gate failures exits 3 first. With certification
enabled, the driver also marks the release preflight blocked and still runs the publisher preflight.
If that passes, it writes `ROUTE_A_BLOCKED.json` and exits 4
([route_a.sh#L1014-L1034](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1014-L1034),
[route_a.sh#L1154-L1202](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1154-L1202),
[route_a.sh#L1224-L1259](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1224-L1259),
[route_a.sh#L1293-L1298](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1293-L1298)).

### 23. Certification refuses invalid records, uncovered failures or a bad worker plan (`from the code`)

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

### 24. The release and publisher preflights can stop the hand-off (`from the code`)

After certification the driver requires the release manifest for the selected tier. The release
preflight takes that manifest and accepts 0 or 2 even when `RELEASE_DESPITE_PREFLIGHT_FAIL=1`.
The publisher's offline `--preflight-only` checks the release and its artifacts against the contract
for that tier. It must exit 0 for the driver to write its final hand-off
([route_a.sh#L1218-L1249](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/route_a.sh#L1218-L1249),
[README.md#L281-L299](https://github.com/PolicyEngine/microcosm/blob/88fadfa8fc21a1b4418055d03a00ce7f3158ebd2/tools/route_a/README.md#L281-L299)).
