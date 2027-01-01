# US net income loss scales

The IRS reports several state income totals as gains minus losses. A small
net can hide large amounts of both. New York's rental net for 2023 is about
-$0.2 billion, and its rental gains plus losses are an estimated $6 billion.

The solver divides each miss by the size of the target and stops counting
past the loss cap. A state whose net is close to zero can start past the cap,
where the solver has no reason to improve it. The ACS local release tool can
measure these misses against estimated gains plus losses instead. The target
itself stays the same.

This option is off by default and has been off in every build so far.

## Settings

`tools/build_us_acs_local_release.py` accepts these settings at every stage.

| `--net-income-scale-rows` | State totals affected |
|---|---|
| `none` | None, the default |
| `rental` | Rental and royalty income in the 50 states and DC |
| `net_income` | Those 51 totals plus partnership and S corporation income and Schedule C business income, 153 totals in all |

`--net-income-scale-cap` gives the selected rows a positive finite cap.
Omitting it keeps their existing caps. The tool applies geography caps
first, including the `county_rows` scope.

For a state and district calibration with a cap of 10 on rental rows only,
add `--net-income-scale-rows rental --net-income-scale-cap 10`.

For a county calibration with the usual run-wide cap of 10, add
`--net-income-scale-rows net_income`.

Materialize does not read the list. A fresh calibration can use an existing
materialization. Resuming requires the same solver settings, including the
scale list and its digest. Finalize and package use the calibration records.

## Calculation

For each selected state total, let `net` and `returns` be the IRS figures
for 2023. Estimate the state's losses from its share of national returns
for the same kind of income.

```text
losses = national losses × state returns / national returns
B = |target| × (net + 2 × losses) / |net|
old scale = max(|target|, 1)
new weight = old weight × sqrt(B / old scale)
```

The ratio keeps B in the target's dollar year. Within each kind of income,
the target divided by the net must have a common positive value across
states, within a relative tolerance of one part per million.

The old weight includes the chosen weighting rule and family multipliers.
Only selected rows receive the square-root adjustment. If caps differ, the
solver receives the equivalent single-cap loss.

## What stops the build

- A listed total is missing from the training targets, or is there twice.
- The training targets have such a total for another tax year, state or table.
  When the targets move to a new tax year, the list has to move with them.
- A target isn't its listed net times the one factor of its kind of income.
- A net is zero, a figure isn't finite, or B is below the size of the target.
- The list has another number of rows, a repeated name, or other checksums
  than the script that writes it.

## Sources

The two inputs are in PolicyEngine/chronicle under `db/data/irs_soi/`.

- `historic_table_2/23in55cmcsv.csv` supplies state and US totals at
  `AGI_STUB` zero. Amounts are in thousands of dollars and returns are counts.
- `table_1_4/23in14ar.xls` supplies national losses from row 9, in thousands
  of dollars.

| Income | Amount and returns | National loss cells |
|---|---|---|
| Rental and royalty | A25870, N25870 | BO9 |
| Partnership and S corporation | A26270, N26270 | BS9 and BW9 |
| Business | A00900, N00900 | AI9 |

State losses are estimates. The calculation assumes the same losses per
return across states. The national rental figure also includes farm rent
that the state figure excludes.

Regenerate the committed list from the pinned CSV in the workspace environment.

```sh
uv run tools/build_us_net_income_loss_scales.py \
  /path/to/23in55cmcsv.csv tools/us_net_income_loss_scales.json
```

The generator checks the CSV checksum and records both source checksums,
the four spreadsheet figures and each row's inputs and ratio.

## Reading the results

`calibration_summary.json` and the diagnostics' `build` block record
`net_income_scale`. Its rows give the signed design estimate, target,
original and new scales and weights, cap and whether the starting error
exceeds the cap times B.

Use `row_cap_census` in that block to count training rows beyond their own
limits. The diagnostics' top-level `past_cap_census` keeps the default
target scale and the solver cap. The fit and held-out error tables still
use target amounts. When caps differ, the solver's individual target
weights and scales include the single-cap transformation.

`tools/compare_us_local_area_builds.py` reads the option from a stored build.
Its scorecard names the rows with another scale and cap when only one of the
two builds used the option.
