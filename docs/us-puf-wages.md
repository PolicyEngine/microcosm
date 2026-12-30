# Copied filers’ wages (#1191)

Set `MICROCOSM_US_PUF_WAGE_ADD_BACK=1` when running
`tools/build_us_puf_support_base.py` to
restore traditional workplace deferrals. The default keeps the old H5 layout.
The staged builder includes the switch in its checkpoint configuration.
Use a fresh base for this option. A fiscal refresh inherits the base choice.

The donor pin in `puf_support.py` measures the filers’ return wage before
export. Both export paths preserve that column as `puf_return_wage` and
replace `employment_income_before_lsr` with gross pay. Only primary PUF
heads and spouses with positive wages receive an addition. Other rows keep
their original wage in both columns. Each person gets a separate limit.
The engine's annual 401(k) limit and age schedule apply proportionally to
all four desired amounts. Only the traditional share goes back into pay.
The current forest supplies 401(k)s. Missing 403(b)s contribute zero.
Even a deferral larger than the return wage can fit inside gross wages.
A zero return wage gets no addition even with a stray positive draw.

The base summary records the unweighted addition, affected people, year
and SHA-256 of each ordered vector of pandas value hashes. A redraw uses
the saved predictor and rebuilds pay from it. Fiscal refresh writes the new
receipt to `artifacts/puf_wage_add_back.json` and drops the saved column
before release. Keep that column through any intervening base processing.

## Which wage belongs where

These are consumer recommendations. The switch changes pay at export,
so earlier predictors still see the pinned wage on copies.

| Consumer in us_runtime | Wage concept |
| --- | --- |
| PUF donor aging, prediction, placement, level checks and retirement redraw | Return wage for tax-file comparisons and reproducible draws. |
| ESI premium assignment and other health insurance | Gross earnings for survey matching. An employer premium is not employee pay. |
| ORG wage and overtime estimates, tips, wage-based hours estimates | Gross pay before deferrals. National hours_worked.py uses HRSWK, A_HRS1 and WKSWORK directly. |
| QBI | Neither personal wage for the business wage limit. qbi_inputs.py uses business W-2 pools and self-employment income. Use taxable income for the statutory phase-in. |
| Eligibility | eligibility_inputs.py derives household facts without this wage. Use gross for earnings tests and SSI disability predictors, taxable wages for AGI-based tests. |
| Retirement distributions, disability, workers’ compensation, child support, childcare, adult care, housing, energy, prior-year survey income and voluntary filing predictors | Gross for matching survey earnings. Use the return concept for a tax-return comparison. |
| SCF wealth, auto loans and education debt, SIPP vehicles, Head Start and financial assets, SNAP asset propensity | Gross for survey earnings and resources. |
| Payroll and income tax | Gross for Medicare and capped Social Security earnings before separate payroll exclusions. The engine subtracts traditional deferrals once for income tax. Roth stays taxable. |

## Open exclusions

Box 1 also excludes qualifying employee health premiums paid pre-tax
through a cafeteria plan (§125), qualifying employer or salary-reduction
HSA contributions (§§106 and 125), and excludable dependent-care assistance
(§129). After-tax premiums and direct personal HSA payments do not qualify
for these payroll exclusions. Excess dependent-care benefits can be taxable.
This step adds none of these amounts. The engine lists them separately in
`gov/irs/gross_income/pre_tax_contributions.yaml`, so its taxable wage can
still differ from the return when those inputs are present.
