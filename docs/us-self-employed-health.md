# Self-employed health premiums

The national base draws one deduction per copied return from the
[aged tax donor](us-puf-donor-aging.md). The draw comes last. The
intermediate base carries it as `tax_unit.puf_se_health_deduction`.
Fiscal refresh removes that column when it places the premiums. A base
with tax-file copies must carry the draw when it loads. Rebuild an older
base before running fiscal refresh. The stacked pool drops this column
after donor aging, so fiscal refresh refuses a stacked pool.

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

The limit pass uses the release worker pool when available. A limit can
round up in the engine. The build caps it at the person's earnings in
64-bit precision. The release check compares those amounts exactly.

A return keeps its draw if it fits. If at least half fits, the return
keeps its limit. Only the remaining dollars need a home. If less than
half fits, the whole draw and the return's weight move together.
Only returns with no draw and a positive limit can receive a premium.

## How the build moves premiums

Groups use joint status and the filers' signed money income plus capital
gains. Bands start at $25,000, $50,000, $100,000, $200,000 and $500,000
above the open bottom band. Every group finishes each search before the
next search starts. First try the same band and filing type. Then try
both adjacent bands of that type together. Finally try both filing types
in the same band and then at each greater distance.

Within each group, lay out the displaced draws from largest to smallest.
Each spans its return's weight. Order empty returns by a random draw
keyed to the build seed and tax unit ID. Take the first whose limit covers
the current amount. It gets the mean over its own weight, which can span
several draws. Skip stretches no return can carry and retry them in the
next search. Take a last return that crosses the end only if it reduces
the gap in weighted returns. Divide the remaining dollars over its full
weight. A tie waits for the next search. The build adds weights exactly, so
rounding never decides a tie.

After all searches, try the remaining stretches on open returns in order
of decreasing limit. Go past a return whose weight is too large for what is
left. Cap each premium at the limit. Share clipped dollars and dollars from
partially retained draws among the group's receivers in proportion to their
holdings. Stop raising each premium at its own limit or the group's largest
displaced draw, whichever is lower.
A group with no receivers leaves its extra dollars unplaced.

The receipt `us_se_health_premiums.json` gives the weighted returns and dollars
that hold a premium in each half, before calibration. `held` counts each return
once, even on a survey return with two holders. The release publishes the
receipt and the finished file, which shows every premium placed. So the receipt
gives no total of the draws, of what moved or of what found no place: with the
file, one could give a return's draw away. The build keeps those totals in
`us_se_health_placement_full.json`, directly under `--out` and outside the
release's files, and prints the placed share of the drawn returns and dollars.
No limit applies to that share yet. The build itself stops if matching places
more than was drawn.

## Medical expenses

A positive direct premium on a copy replaces the survey amount for medical
expenses and Medicaid eligibility. Schedule A excludes premiums deducted
above the line. The survey rule leaves the medical premium unchanged where
the Medicare proxy rules out Part B. Copies with zero direct premium also
keep the survey fallback. Neither rule edits the reported or residual
premium. The residual still runs after coverage take-up and feeds SPM
medical spending with the modeled premium components.
