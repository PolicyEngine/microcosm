# Dependents who file their own returns

## Fitting and scoring

The national fiscal refresh and local ACS builds count dependents' own
returns in IRS targets when you pass `--separate-dependent-returns` with
`--dependent-voluntary-filing-share SHARE`. Required returns count in full.
The share, from 0 to 1, applies to other dependents with positive wages.
Both builds leave this option off by default.

`score_us_fiscal_targets.py` uses the file's recorded setting by default
and falls back to `filers` for older files. Pass `--soi-population filers`
to exclude separate returns even on a file built with them. To score a
reference under a candidate's settings, use `--filing-settings-from` with
the candidate H5. Head-to-head scoring defaults to `filers` for both files.
Both scorers accept `--soi-population filers+dependent-returns@SHARE` and
record the rule used.

## Running the diagnostic

Run the diagnostic on a finished file with its ledger facts.

```sh
uv run --no-sync python tools/report_us_dependent_returns.py \
  --h5 finished.h5 --ledger-facts consumer_facts.jsonl --out report.json
```

The report uses the file year and final household weights. The default batch
size comes from the fiscal release. Pass `--maximum-microsim-batch-size 0` to
process every household together. Keep the report private and apply the usual
aggregate release checks before sharing results.

## Reading the comparison

* `today` uses the release's filer mask, including ACA credit filers, and
  its aggregation over all members.
* `required` keeps the claimant unit's tax, credits, status and size.
  Person amounts count only the head and spouse, including the person
  inputs to combined partnership and S corporation income. A second
  simulation gives each dependent a separate tax unit with both dependent
  flags set. Household, family, marital and SPM membership stay fixed.
  Amounts the model attributes to the claimant stay off the new return.
  Only required returns enter this total.
* `upper_required_plus_wage_earners` also counts every other dependent
  with positive wages. This bounds the wage-filing scenario. It does not
  estimate how often dependents file to recover withholding.

People count once per appearance on a return. A dependent on two returns
therefore contributes twice. Each AGI interval includes its lower endpoint
and excludes its upper endpoint. Different IRS tables can supply overlapping
intervals. Do not sum across tables. Dollar targets use the build's projection
factors except for the fixed loss limit. Counts stay at source. Historic
Table 2 bands retain their shares when a national control replaces the total.
The diagnostic can show a comparison even for a band excluded from the fit.

The percent difference is 100 times the model minus IRS gap divided by the
IRS figure. A missing fact or zero denominator gives a null percentage.
Table 4.3 shares use the same tax year's all-return total less the total
excluding dependent filers, divided by the all-return total. Model shares
use the separate returns' contribution divided by the scenario total.

Changes pair each original tax unit with all its dependent returns. A
record contributes if its weighted change is nonzero. The effective count
is the squared sum of absolute weighted changes divided by their sum of
squares, or zero with no contributors. Opposing changes can cancel in the
total while both contribute to support.

The four filing combinations show weighted person amounts before masking
or splitting gains from losses. Interest is taxable interest and dividends
are ordinary dividends. Copies with PUF tax detail take precedence over
the source survey. Missing or unrecognized provenance appears as `unknown`.
