# Self-employed health premiums

The national base draws one deduction per copied return from the
[aged tax donor](us-puf-donor-aging.md). The draw comes last. The
intermediate base carries it as `tax_unit.puf_se_health_deduction`.
Fiscal refresh removes that column when it places the premiums. A base
with tax-file copies needs the draw before it can run this step.

## When the premium is set

Coverage, both Schedule C components, farm and partnership earnings,
disability income and retirement contributions are in place before the
first eligibility calculation. The build sets `is_self_employed` for anyone
with positive combined Schedule C income, farm operations income or
partnership self-employment earnings. It leaves the coverage inputs alone.
It checks the coverage, earnings and attribution columns again before ACA,
after the survey premium draw and before export.

On original survey rows, a flagged person below 65 with no Social Security
disability income and no job coverage gets the reported non-Part-B premium.
Everyone else gets zero. The local ACS step uses this rule on missing
cells after the coverage and income transfers. Where native SEMP stands,
the transfer has already zeroed its separate business components.

## Which return can use a deduction

On copies, only a head or spouse outside the Medicare proxy can hold a
premium. Employer coverage on either filer bars both. For returns with
positive business earnings the build reads the engine's
`self_employed_health_insurance_earned_income_limit` in household batches.
Form 7206 splits the deductible half of self-employment tax by shares of
positive profit and subtracts the pension deduction from Schedule C.
The largest remaining business sets each person's limit. The eligible
filer with the larger limit holds the premium. A tie goes to the smaller
person ID.

A return keeps its draw if it fits. Otherwise the full amount enters the
matching pool. Only returns with no draw and a positive limit can receive
one. Groups use joint status and the filers' signed money income plus
capital gains. The lower bounds are $25,000, $50,000, $100,000, $200,000
and $500,000 above the open bottom band. Each group gets first use of
its own receivers. Next come adjacent bands of the same filing type.
Then both filing types qualify, starting in the same band and moving
outward.

The build draws receivers by seed and tax-unit ID until their total
weight matches the displaced returns as closely as whole rows allow.
It can replace the last row to improve the match. It ranks amounts and
available earnings from low to high. Each receiver gets the mean of the
donor amounts over its share of the weight. An amount can cover several
receivers. If receivers run short, only the matching share of the dollars
moves. The build assigns clipped dollars to spare capacity among the
selected receivers, largest limit first.

The aggregate receipt in `build/us_se_health_premiums.json` gives weighted
returns and dollars by half before calibration. It records draws, usable
draws, actual moves, shortfalls and final holdings. It reports any excess
receiver weight separately. A capped amount can leave dollars unplaced
even when all the return weight moved. Survey rows have no tax draws.
Their final count includes each return once, even with two holders.

## Medical expenses

A positive direct premium on a copy replaces the survey amount for medical
expenses and Medicaid eligibility. Schedule A excludes premiums deducted
above the line. The survey rule leaves the medical premium unchanged where
the Medicare proxy rules out Part B. Copies with zero direct premium also
keep the survey fallback. Neither rule edits the reported or residual
premium. The residual still runs after coverage take-up and feeds SPM
medical spending with the modeled premium components.
