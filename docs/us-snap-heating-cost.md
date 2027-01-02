# SNAP utility scenarios

Leave `--heating-cost` unset for the existing build. Enabled builds cannot
run in the cloud yet. Before enabling either scenario locally, commit both
`heating_cost_2024.csv` and `heating_cost_2024.json` beside
`microcosm.build.us_runtime.heating_cost`. Neither file ships in this change.
The national build and local packaging step require a clean checkout.

To create the pair or regenerate it for comparison, run
`python tools/build_us_heating_cost_reference.py /path/to/csv_hus.zip`
with the pinned 2024 one-year ACS housing PUMS. The tool reads the new pair
as the builds do before it replaces the old one. It stops if the country or a
state has no home for one of the eight combinations of tenure and reported
SNAP receipt, because the builds refuse such a table. Compare both files with
their committed versions using `git diff`. The JSON records the archive
and CSV hashes. Staging summaries, checkpoints, the national build's
`input_coverage.json` and the local build's gate report record the CSV hash
as `heating_cost_sha256`.

Use `--heating-cost heating` or `--heating-cost heating_or_electricity` on
`tools/build_us_fiscal_refresh_release.py`, or pass the same setting to
`tools/build_us_acs_multispine_base.py` and each stage of
`tools/build_us_acs_local_release.py`. Use a fresh checkpoint directory.
The only engine override is the annual SPM-unit Boolean
`has_heating_cooling_expense`. Each SPM unit shares the home's answer.
Group quarters get false. Neither choice changes reported SNAP receipt.

Heating requires a separate payment for the main fuel. The broader scenario
also accepts a separate electricity bill because the ACS does not identify
cooling use. This can include homes without air conditioning.

For solar heat (HFL 7), we assume a separate electricity bill (ELEFP 3)
counts as paid heating because the ACS has no code for the solar system's
own cost. For both solar and electric heat (HFL 3), ELEFP 1 or 2 does
not count as a separate payment.

The reference excludes vacant homes, group quarters and unknown answers.
Counts are unweighted and shares use WGTP. Building codes 1, 2 and 3 in the
table mean mobile home, one-family house and multifamily building. Zero
means a pooled dimension. Boats and RVs use the no-building cell, as do CPS
records lacking a comparable building code. With fewer than 50 observations
drop building first and state next, keeping tenure and reported SNAP.
The same source number draws the same percentile for both scenarios.
More than 0.5% unknown in any state stops the build.

Run `python tools/report_us_heating_cost.py FILE.h5 --out report.json`.
Use an enabled ACS build so that the survey answers are available. An older
ACS file without those columns cannot recover them. The report keeps the
file's weights and take-up decisions fixed. State keys are two-digit FIPS.
Shares exclude group quarters and the SNAP denominator uses reported receipt.
An empty denominator gives null. Benefits are annual dollars. Households
count positive-benefit SPM units in an average month and people count their
non-excluded members. Change `--batch-size` to control memory.
