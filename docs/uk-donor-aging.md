# UK donor aging

The UK build imputes from survey donors whose years differ from the
build's: the Wealth and Assets Survey (WAS) round 8, interviewed from April
2020 to March 2022; the Living Costs and Food Survey (LCFS) 2024-25 diary;
the Effects of Taxes and Benefits (ETB) household file for the year ending
March 2024; and the Survey of Personal Incomes (SPI) 2023-24 tape. The
build's price basis is calendar 2024, the year policyengine-uk projects the
dataset from.

Each donor the build fits on reaches calendar 2024 once, right after its
cleaning and before any step reads its levels: the fit and its predictors, the sign gates, the
support clips, the derived-total caps and any factor that divides by a draw
mean. The aging runs on the shared kernel, `microcosm.build.donor_aging`
(microcosm#2147), which the US PUF donor uses too
([US PUF donor aging](us-puf-donor-aging.md)). The SPI income spine ages its
draws instead, for the reason given below.

Until this change no WAS stage aged its donor. Every WAS value the build drew
sat at round-8 levels until a later step moved it. The regional property
uprating moved owners' property; nothing moved non-owners' property,
Northern Ireland's rows, financial wealth or debts.

## Where it is declared

A stage that ages its donor declares an `age_donor_columns` operation that
names its plan in [`uk/donor_aging.json`](../packages/microcosm-build/src/microcosm/build/uk/donor_aging.json).
The stage also lists that file among its artifacts, so a change to any plan
re-keys the stage's cache entry. A plan has:

- a placement, `from`, saying when the donor's values were measured;
- groups of columns, each moved by one leg (the UK uses one `signed` leg per
  group, so a negative amount takes the same factor as a positive one);
- follow rules, for a total whose parts take different indices;
- the columns it leaves unaged, each with a kind (`structural`, `replaced`
  or `held`) and a reason;
- optionally, a `recipient_deflation`, for a predictor that no one factor
  can age: one amount of several parts that the engine ages on different
  indices. The donor holds the column, and the recipient reads it as the
  engine's parts instead, each taken back to the donor's placement by its
  own index (`resolve_recipient_deflation`).

The shared reader, `microcosm.build.donor_aging_declaration`, reads the plan.
`microcosm.build.uk_runtime.donor_aging` resolves each leg's factor, and
`age_uk_donor` ages the frame. The kernel refuses a donor whose columns the
plan does not declare exactly, so a money column added to a donor later
cannot enter unaged: it needs a group, or an unaged entry with its reason.

## Placement

A `calendar_year` placement reads the index for that year. A `fiscal_years`
placement puts each April-to-March year on the calendar-year index at three
quarters of its first year and one quarter of the next (microcosm#1113), and a
survey round over several years takes their mean. WAS round 8 therefore sits
at its centre: 0.375 of 2020, 0.5 of 2021 and 0.125 of 2022 (María's ruling
of 17 December 2026). The destination is the plan's `to_period`, calendar
2024, unless a leg declares its own `to`.

## Bases

- `engine_variable`: the index policyengine-uk uprates the named variables by
  (`Variable.uprating`). Every variable a group names must name the same
  index, so a change to the engine's mapping stops the build. The factor
  stays in step with the engine's own uprating from 2024 on.
- `engine_parameter`: a named engine index.
- `vendored_litre_proxy`: road fuel's publisher outturn, the DESNZ pump-price
  ratio times the HMRC litres ratio over the ONS population ratio (María's
  ruling of 14 September 2026). The engine's litre-proxy index is recorded
  beside it, not applied.
- `vendored_ratio`: one vendored concept at two fiscal starts.
- `plan_group`: a group of another plan, for donor columns whose recipient
  copies that plan's donor aged.

The resolver reads an engine index level only where the engine's own growth
for the next year confirms it. policyengine-uk fills some series back with a
placeholder before they start: house prices and GDP per head hold 1.0 before
2021 in 2.180.0. Such a level is cast back from the first confirmed one by
the engine's growth. An index that neither confirms nor casts back within
three years stops the build.

## The donors

The factors quoted are to calendar 2024 on policyengine-uk 2.180.0.

- **WAS wealth (`was_wealth`).** Aged after cleaning, whose identities hold
  on every row, and before the chain. Each column takes the index the engine
  uprates it by. On house prices (1.123) go the main residence, other
  residential property, its buy-to-let part and the drawn remainder of
  property. On GDP per head (1.226) go land, buildings, financial wealth and
  every debt; the student loan balance, which has no engine index of its own,
  goes there too, as it sits inside net financial wealth. The income
  predictors move as well (María's ruling of 17 December 2026): employment and
  household income on average earnings (1.201), self-employment on mixed
  income (1.071), private pensions on the private pension index (1.152),
  and rental income on GDP per head. `property_wealth` follows its parts,
  which take two indices; the other totals move with their parts. Counts,
  fractions, tenure and region are structural. Council tax is held: the
  engine declares no uprating for `council_tax`, and its OBR council-tax
  indices hold a placeholder 1.0 through 2023.

  Capital income is held on the donor and deflated on the recipient
  (María's ruling of 18 December 2026). WAS records investment income as
  one amount, interest and dividends together, and the engine ages those
  parts on indices about four times apart, so no one factor ages the
  donor's amount: the interest index would age a household living on
  dividends far too much, and GDP per head would barely move a household
  living on interest. The recipient's capital income comes split, so the
  stage reads it as the engine's five parts and takes each back to the
  round's centre by its own index: savings and ISA interest on household
  interest income (4.634), dividends inside and outside ISAs and other
  investment income on GDP per head (1.226). The pair then meets on
  round-8 terms, each recipient with its own mix. The stage refuses a run
  in which the parts do not sum to the engine's `capital_income`.
- **WAS Lifetime ISA (`was_lisa`).** Aged after the credibility rule, whose
  ceiling screens round-8 balances. The balance takes the engine's index for
  `lifetime_isa_balance` (GDP per head), earnings and household income take
  average earnings, and gross financial wealth, savings and the two ISAs take
  `was_wealth`'s factors, since the recipient's copies are `was_wealth`'s aged
  draws.
- **Company cars (`company_cars`).** Round-8 list prices take the engine's
  index for `company_car_list_price`, CPI, from the round's centre (1.203). The
  step from calendar 2021 it replaces gave 1.200.
- **LCFS (`lcfs_consumption`).** The diary year sits a quarter past calendar
  2024 (microcosm#1164), so diary spending steps back on CPI by a factor below
  one. Its income predictors are the FRS 2024-25 year's and take one, and
  road fuel takes the litre proxies from calendar 2024. Electricity, gas and
  domestic energy consumption are replaced: the stage converts the diary's
  spend to kWh and prices it back at calendar-2024 prices.
- **ETB VAT and ETB services (`etb_vat`, `etb_services`).** The FYE-2024 file
  is placed at calendar 2023 and takes a full year's step: disposable income
  on average earnings, education on CPI, rail and bus support on their
  published outturns. The services donor's DLA and PIP amounts are held as
  the tab gives them.
- **SPI income spine.** The stage draws first and ages the drawn values after,
  since aging the donor would change its joint draw: a multi-output forest
  weighs each output by its scale. Its indices are declared in its stage-1
  fit operation (`income_uprating_variables`) and read through the resolver's
  engine reader and growth check. Interest and other income follow HMRC's
  published 2023-24 bands, then the OBR's savings income path.
  `property_components` takes the same factors for the tape's profit and
  finance costs.
- **NTS, APS and salary sacrifice.** Nothing to age: the NTS donor draws trip
  counts, and its income band is a code on nominal edges; the APS and salary
  sacrifice donors share the spine's 2024-25 window.

## What moves

Aging the WAS property targets by one house-price factor leaves owners in a
region with a reference row where they were. The regional factor divides the
calendar-2024 reference by the draw's mean, which now sits at 2024 levels
too. Their land and buildings move by about 1.09, GDP per head over house
prices. Non-owners' property and every Northern Ireland row move to
calendar 2024. Every household's financial wealth and debts move by GDP per
head, and with them Universal Credit and Pension Credit capital. Every
predictor pair meets on one basis, so a recipient is matched to the donors
in its own position; the net effect on the draws shows in a build.

Universal Credit's tariff income threshold (£6,000) and capital limit
(£16,000) and Pension Credit's deemed income threshold (£10,000) are fixed
in cash, so moving financial wealth to 2024 levels moves some households
across them, and the Universal Credit and Pension Credit caseloads with
them. The stage's receipt counts these households (below).

## The support gate

The committed WAS support-bound files keep the donor's round-8 levels, so
building them needs no engine. The `uk_support` gate scales each bound by
its column's factor in the stage's declared plan, resolved on the installed
engine. A total whose parts take two indices takes the range of their
factors, so its bound stays outward. The gate's details record the plan and
the factors. The LCFS and ETB bound files carry their factors already.

## Receipts

Each aging stage writes the kernel's receipt under `donor_aging` in its
evidence: per group and leg, the factor, the basis and the weighted level
before and after, with each leg's lineage (the index, its placements and
levels, and any level cast back). The receipt carries aggregates only.
Levels resting on fewer than ten donor records are withheld, and record
counts below ten are written `<3` or `3-9`.

The WAS wealth stage writes two more blocks:

- `capital_income_deflation`: each part's engine variables, factor and
  lineage; then, over all recipients and in each decile of equivalised HBAI
  net income, `implied_factor`, the weighted capital income over that income
  on round-8 terms (the single factor that the parts' factors amount to over
  the mix), and each part's share of the weighted capital income. A cell's
  figures are withheld where one or two source households carry its capital
  income or any one part of it.
- `capital_thresholds`: for each threshold, read from the engine at the
  plan's destination, the recipient households whose drawn financial capital
  (savings, cash ISAs and share-like holdings, the capital that Universal
  Credit counts) is above it as drawn, above it with the aging taken off
  (each column over its factor), and the households that cross it. The
  difference is the aging of the drawn values alone, not of the predictors.
  The unit is the household, before the engine splits capital between
  benefit units; property is left out, since the regional property
  uprating sets owners' levels after the stage. Each figure gives its
  weighted households and the band of distinct source households behind it.
  The figures differ by the households between two cut points, so where any
  such group rests on one or two source households, every figure but an
  exact zero reads `<3`.

Both count support over every row a figure sums, so a household's
geographic clones count once.

## Adding a donor column

Declare the column in its stage's plan, in a group whose index the engine
uprates it by, or as unaged with its kind and reason. A follow column needs
a rule naming its bases. Then rerun the stage's tests and the engine test,
`packages/microcosm-build/tests/engine/uk/test_uk_donor_aging.py`, which
resolves every plan on the installed engine.
