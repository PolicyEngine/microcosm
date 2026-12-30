# US PUF donor aging

The US build imputes tax detail from the processed IRS PUF donor,
`puf_2024.h5`. Its records are from tax year (TY) 2015. The archived
generator (commit `42ed5d45`) aged most of their dollar columns
to TY2021 levels, some by a factor that is not the column's own, and some not
at all. Its 2021-to-2024 step never ran (microcosm#1248). The audit is in
[`docs/evidence/us-puf-donor-uprating/`](evidence/us-puf-donor-uprating/README.md).

The donor build now ages every dollar column of the donor to the build year,
once, by one declared plan. It does this before any step reads the donor's
levels: the QRF fit and its predictors, the positive rates that
sparsification keeps, the tail and recipient-share bounds, the capital-gains
tail and the donor-level pin at finalization. Targets and donors then carry
one level for each concept, and calibration fits the composition of the
population, not the levels of the donor.

The capital gains tail uses the aged sum of short-term and long-term gains.
Its cutoff is the lower of the weighted 99.5th percentile of positive sums
and the fixed ASEC ceiling of $1,999,998. Only sums above that cutoff enter
the tail. The weighted 99.9th percentile must exceed the ceiling. See the
[selection and support rules](us-multispine-operator-ordering.md).

The same return supplies its aged cash and noncash gifts in full to the
head of the new copy. Spouses and dependents on that copy hold zero gifts.
The original household keeps its own amounts on its remaining weight.
The copy keeps the host's wages and business income. The engine uses the
copy's own positive adjusted gross income to limit the deduction.

## The rule

The unit of aging is a group of columns. A record's *leg* is the sign of the
sum of the group's members on that record: `pos`, `neg`, or `signed` (one
factor for both signs, for a published "net income less loss" line). Every
member of a record takes the factor of the record's leg, so the ratios inside
a record do not change.

For each group and leg, the factor is the level at the build year over the
donor's weighted level per carrier on that leg. A leg gets its build-year
level from one basis:

- **Anchor.** The TY2023 SOI amount per carrier of the group's published line
  (Table 1.4, or Historic Table 2 where Table 1.4 has no such line), from the
  feed rows that the targets also use. The targets' own factor ages it from
  TY2023 to the build year: `TargetProjectionFactors.for_soi_measure` in
  `us_runtime/target_aging.py` gives the same factor, series and lineage that
  `age_us_dollar_targets` gives an SOI row of that measure. So the aged donor
  carries the published level, whatever factor its file carried before.
- **Residual.** The factor that brings a published parent line to its level,
  given the factors of the parent's other members. This is for a column that
  SOI reports only inside a total.
- **Index.** AGI per return, the targets' default projection, from the level
  that the donor's file carries to the build year. This is for a column with
  no comparable published line. Before aging, a per-record gate compares the
  donor's regular records with the TY2015 source field times the carried
  factor. The donor build refuses a check below a 99% match share.

The Schedule A amounts (real estate taxes, interest paid, and cash and
non-cash charity) take the index, though Historic Table 2 publishes them. Only
itemizers report them, and after the 2017 tax law fewer and richer filers
itemize. A published amount per itemizer does not describe the donor's TY2015
itemizers, so an anchor would inflate them.

The taxable refunds of state and local income taxes take their Table 1.4
anchor: a refund is income only of its carriers in every year, so the
published level per carrier describes the donor's carriers. No target sets
how many records carry a refund, so the donor keeps its TY2015 share of
carriers. Fewer returns itemize after 2017, so fewer report a taxable
refund: the anchor corrects the level per carrier, not that count. Five
deductions stay on the index. Table 1.4's
student loan interest deduction is of TY2023, in the federal payment pause
(interest started again on 1 September 2023), so an anchor would carry the
pause's level into the build year (ruled 17 December 2026). The column moves
to its anchor when the feed has a tax year outside the pause. The educator
expense and health savings account deductions have no feed line: the IRS
combines some of their Table 1.4 cells to prevent disclosure, so Chronicle
does not read them (PolicyEngine/chronicle#497).

For capital gains the sum of short-term and long-term amounts selects
one factor for both terms, even when their signs differ. A net gain takes
the Table 1.4 gain per return with a gain. When the two terms cancel
exactly, both take the gain factor and the net stays zero. A net loss
follows the AGI per return index from its carried level. The donor holds
full losses. Table 1.4 limits deductible losses, so its loss amount cannot
anchor the donor. Collectibles and unrecaptured section 1250 gains follow
the same factor as long-term gains. Direct distributions have their own rule.

Two retirement deductions each have their own AGI per return group. The
pinned 2023 IRS SOI Table 1.4 gives the self-employed pension total without
a count of returns. It has no IRA deduction line. Neither amount has an
anchor per claimant. The source checks use `E03300` for the pension and
`E03150` for the traditional IRA. Tax-file copies keep both aged draws.
The pension split uses each filer's positive net Schedule C income.
The IRA split adds wages to that amount. The forest uses the signed sum
of both business columns to predict the other three amounts.
On original ASEC rows the [retirement stage](us-multispine-operator-ordering.md)
scales one SCF contributor's account mix to the reported total. Only
proportions are used. The 2021 IRA and 2022 workplace amounts are not aged.
The forest learns from these survey rows and fills the two workplace
amounts and the Roth IRA on copies.

The self-employed health insurance deduction has its own Table 1.4 anchor.
The build checks the processed return total against TY2015 `E03270` times
the AGI per return growth to TY2021, `1.3559989182295513`. The
[factor audit](evidence/us-puf-donor-uprating/receipts/puf_donor_factor_audit.json)
identifies this growth. The same 99% match rule applies before aging.
The anchor divides `self_employed_health_insurance_ald` by
`self_employed_health_insurance_ald_returns` at the TY2023 all-returns row.
The build projects that mean with the AGI series. It divides the result by
the processed donor's weighted mean among carriers to get the factor.

Schedule C uses the sum of ordinary and specified service income. A profit
takes Table 1.4's `business_net_income_amount` per `business_net_income_returns`.
A loss takes `business_net_loss_amount` per `business_net_loss_returns`.
The IRS gives the size of the loss. Both columns keep their signs and take
the factor for their sum. The donor build requires all four national rows
for 2023. A missing row stops it and the error names the missing measure.

When the draw has only service income, both service flags favor the
filer with the larger survey amount on the drawn side of zero. Next
comes the size on the other side, then the usual business activity
measure, then the head. If either filer has the service flag, only
flagged filers share the draw. Otherwise the usual survey split applies.
Reconciliation keeps a qualified loss in the service column when its
holder has the service flag.

The targets age both dollar amounts and the Historic Table 2 net by the
same net business income factor. Counts stay at source. This preserves
any difference between the two tables in proportion to the net.

Rent and royalty still take one factor from Historic Table 2's net.
Where that net is small next to the gross amounts, a small difference in the
donor's mass on either sign moves the factor a lot. So the receipt gives each
sign's level per carrier before and after aging, and marks an anchor or
residual factor outside 0.5 to 2 for review. The mark does not stop the build.
Rent and royalty can move to separate anchors when matching lines arrive.

A column outside every group *follows* group members: it takes the record
factor of its base (a derived column keeps its ratio to its base), the sum of
its components each aged by its own base, or the ratio of a base sum's
positive part after and before aging. Flags and years are *structural* and are
not aged. No deduction is classified as *replaced*.

## Where it is declared and where it runs

| Part | Location |
|---|---|
| Declaration: every donor output's group, legs and basis, or its follow or unaged rule | `packages/microcosm-build/src/microcosm/build/us/puf_donor_aging.json` |
| Shared kernel (no country's columns or sources) | `microcosm/build/donor_aging.py` |
| US resolver: reads the declaration, the feed and the build year, runs the gate, ages the donor | `microcosm/build/us_runtime/puf_donor_aging.py` |
| Spec step | `kind: age_donor_columns` in the `puf_tax_detail` stage of `us/spec/sources.yaml` |

The step runs in the donor path after the Schedule E line 32 alignment
(#1251) and the E19200 mortgage split, and before every step that reads donor
levels: the capital-gains metrics, the mortgage quarantine's removed masses
and the predictors. The $10 million mortgage screen reads the stored values.

The base tool (`tools/build_us_puf_support_base.py`) and the pool tool
(`tools/build_us_multispine_pool.py`) both read the feed with
`--ledger-facts`. Under both location rules the base tool requires it; a
`--stage all` build checks at its start, before any step, that the feed can
age the donor. The pool tool also pins the feed's SHA-256
(`--ledger-facts-sha256`). Give both tools the feed that the release compiles
its targets from, so that the donor's anchors and the targets come from one
feed.

The donor build refuses a donor whose outputs the declaration does not cover
exactly: a column with no declaration, a declared column that the donor does
not have, or a donor that is aged twice.

## Education credits

The donor joins E87521, E87530 and E03230 through the same TY2015
record and weight checks as Schedule E. Aggregate replacements lack
student evidence. Both amounts are zero on those rows.

* Form 8863 line 1 (E87521) is the tentative American Opportunity
  credit. Its brackets and $2,500 student limit are fixed. The processed
  credit was uprated, so the draw uses the original amount.
* Form 8863 line 10 (E87530) and the expired tuition deduction (E03230)
  cover distinct students under section 222(c)(2)(A). Assign the
  deduction to Lifetime Learning. Check the processed deduction alone
  against E03230. Age the source sum by AGI per return.

The primary QRF draws `puf_aotc_credit_total` then `puf_llc_tuition_total`
in the former tuition slot. Later targets condition on both raw draws.
The build thins tentative credits in seeded tax unit order. It keeps
the whole draws nearest the donor share by weight. It never scales them.
Lifetime Learning tuition keeps the dollar adjustment and level pin.
Only the student amounts and facts survive placement.

Divide the tentative credit by $2,500 and round up. Use that many
full-time college students, youngest first, breaking ties by person ID.
Split evenly. A share through $2,000 equals tuition. Above $2,000 each
additional dollar represents four dollars of tuition. A shortage leaves
at most $2,500 per student on the return.
Every person needs a known student flag. The retiring two-spine pool fills it
for ACS people after the draw, so there a missing flag reads as no. Any other
value stops the build, a 0 or 1 included, and so does a missing flag on any
other route.

Move the excess to student returns with zero credit. First match joint
status and signed return income within bands cut at $25,000, $50,000,
$100,000, $200,000 and $500,000. Try neighboring bands before relaxing
joint status. The build seed orders receivers by stable tax unit ID.
Skip separate filers. Try wider groups before taking a return more than
twice the remaining weight. Sort both sides and give each receiver the whole
number of students that keeps the running weighted total nearest to the
donors' own. The move then adds half of one receiver's weight at most, apart
from rounding in the last digit. It loses more when the receivers have too few
students, or weigh less in total than the donors. The receiver splits its credit
among that number of students, even when the credit would fit fewer. One exception remains: when the walk finds a group no
return at all, the free return nearest its weight takes a single student,
however much it weighs. Cap the
credit at $2,500 per student and leave the rest unplaced.

The receipt shows no dollar amount and says nothing about the credit that
moved. The finished file is public and shows what each receiver holds, so even
the count and weight of the returns that lost credit could give one return's
draw away. It counts and weighs only the separate and unplaced returns with
Lifetime Learning tuition. Each count needs ten returns with a weight, or none.
The `donor_aging` and `donor_level_pin` records withhold the levels of Lifetime
Learning tuition for the same reason. The copies' drawn returns, students and
credit appear only as ratios to the donors'. The record of the recipient share
bound counts the clipped returns of both totals and leaves out their amounts.
The base build keeps the full receipt in `us_education_placement_full.json`
under `--out`, which no release includes, and prints the placed share of the
drawn credit and tuition. No limit applies to those shares yet.

Place all Lifetime Learning tuition on the youngest remaining full-time
student, else the head, else the spouse. Never use a holder of American
Opportunity tuition. The amounts cannot reveal tuition above $4,000 per
American Opportunity student or above the old deduction limit.

Education checks one complete set of facts per positive tuition amount.
It reports weighted students and tuition for each kind and support role.
The survey transfer still supplies only person tuition. The education
callback preserves it byte for byte. Full-time college students with
tuition through $4,000 get American Opportunity facts. Other holders
get Lifetime Learning facts. See
[operator ordering](us-multispine-operator-ordering.md).

## The donor-level pin

After placement and sparsification, finalization pins the PUF arm's level
per carrier to the aged donor's by sign leg. The tentative American
Opportunity credit is exempt. A donor record is a return, so the arm's
amount for a tax unit is what its head and spouse hold. The two education
amounts stay on the return until after the pin. The pin neither counts
nor moves a dependent's own amounts (microcosm#2105). Social Security (four
columns), taxable pensions (two) and self-employment income with its SSTB
share are joint units. The pin runs before the CPS Social Security restore
(#1178). A leg that the donor lacks goes to zero on the arm.
A leg that the arm lacks stays as it is, and the receipt records it. The
primary PUF execution config (schema 13) requires signed long-term gains,
signed Schedule C amounts and the two education totals. It also covers
service placement and the retirement splits and binds the pin's identity.
The late-resource check rejects older stacked configurations. Published
two-spine pools with materializer versions 3 through 12 remain readable.
The pin matches positive and negative levels separately for each term.

When matching a tail donor to a host, the build estimates the host's
income from the head and spouse. It nets both capital terms across them
and limits the loss in that estimate to $3,000 ($1,500 for a separate
return). The host keeps the full amounts.

### Property tax for owners who don't itemize

A return shows property tax only when it itemizes. An owner household matched
to any other return would end with none, though 95% of owners in the American
Community Survey pay some (microcosm#2242). After the pin, a copied household
that owns its home and has no property tax gets back the amounts its people
held in the survey. Only a filer can hold property tax on a copy, so an amount
that a dependent held goes to the head of the return that claims them. The test
is on the whole household, so a home where any return drew an amount keeps what
was drawn. Whatever else the return drew doesn't matter. Renters stay at zero,
and so does an owner whose survey amount is zero. The pin runs first, so these
amounts don't move the level it sets.

The receipt counts the homes filled and the owners still at zero. It withholds
a group with fewer homes than the donor-aging receipt floor. The primary PUF
execution config binds the rule's identity as `owner_property_tax_carry`.

### Self-employed health insurance in the national base

Both national build paths draw `tax_unit.puf_se_health_deduction` last.
This preserves every earlier draw in the chain. The usual bounds and
donor-level pin apply. Their records and the donor-aging receipt withhold its
donor levels, factors and carrier rates, as they do for the education draws:
the build moves premiums between returns and the finished file shows where they
ended up. The donor-aging receipt does give the anchor: the two IRS rows, the
growth factor and `anchor_level`, the mean per return that they imply. Those
are public. The capital gains transfer keeps the recipient's health deduction.
The fiscal refresh reads the temporary column to set person premiums and
removes it before export. The engine computes the deduction from those
premiums and the holder's earnings limit.

### Rent, royalties and farm rent in the national base

Before the pin, the build compares the weighted share of PUF copies with
rental gains to the donor share and repeats the comparison for losses.
Where the share is higher, it keeps returns in a seeded order until their
household weights reach the donor share of the arm's total weight. The
pin then sets the amount per carrier of each sign.

Farm rent (`farm_rent_income`, Schedule E line 40) takes the same step in a
seeded order of its own, so neither output's order depends on the other's.
The order doesn't look at the amounts. A return that loses its farm rent
keeps its `farm_rent_income_would_be_qualified` flag, which has no effect
without an amount. The survey half has no farm rent, so the rest of this
section is about `rental_income` alone.

Before the capital gains tail adds copies, each survey tax unit and its
copy share the survey unit's income decile. Adjacent deciles form a group
once both halves have at least 50 rental carriers. Any remaining deciles
join the last group. The head and spouse alone supply the income rank
and the rental totals. A zero sum of reported rent clears both filers'
amounts. Dependents keep their own survey rent on both halves.

Within each group, the build orders survey carriers by reported rent
and PUF carriers by pinned rent, breaking ties with a seeded draw keyed
to the source tax unit. Each survey carrier takes the average over its
share of the PUF distribution by weight. If the gains and losses in one
slice cancel exactly, using zero would erase a survey carrier. The build
uses the loss at the lower edge of that slice, except in a last slice
preceded by losses, where it uses the gain at the upper edge.

The build pins the survey amount per carrier to the PUF half's separately
for gains and losses, then divides the result in proportion to the absolute
reported amounts. If a sign has no mapped carriers, the pin records that
it cannot set a level for that sign.
The `survey_rental_map` record gives the seed and salts, grouped deciles,
weighted carriers by sign, donor rates and pin receipts without dollar levels.
Its `farm_rent_income` entry gives farm rent's donor rates and its weighted
carriers by sign before and after the step.

### Capital gains after the tail in the national base

The bounds and the pin read the whole tax file, its largest gains included.
The capital gains tail then copies the returns above its cutoff for the whole
country, so with those levels alone the file holds their gains twice: once
spread over the ordinary PUF copies and once in the tail copies.

The national base therefore levels the ordinary copies again, right after the
tail adds its copies and inside the same stage. The reference is the tax file
without the returns that the tail copied. A return that the tail skipped,
because its filing status has too few recipients, stays in the reference; the
ordinary copies hold half of the country's households, so they bring back
about half of its gains, spread below the cutoff.

The step takes the tail's five columns: short-term and long-term gains,
collectibles, capital gain distributions reported without Schedule D, and
unrecaptured section 1250 gains. For each column and sign:

1. Where more copies hold the amount than the reference's share of returns, the
   build takes it off the excess in a seeded order, as for rental income. The
   order is one for all five columns and doesn't look at the amounts. Copies
   that hold collectibles or section 1250 gains keep their long-term gain
   first, because those gains are parts of it.
2. It scales the amounts to the reference's average per carrier. The
   recipient-share and quantile bounds, read on the reference, hold after the
   scaling, and short-term plus long-term gains stay below the tail's cutoff.
   What a bound takes off goes to the carriers below theirs, so the leg keeps
   its total. The record says how much is missing if every carrier is at its
   bound.

The tail chooses its recipients before this step, on the gains that the pin
left, so its copies don't depend on the step. Weights, the survey half,
dependents' own gains and every other column stay as they are. The tail scales
by households and the donor counts returns, so the copies hold less than the
donor's gains above the cutoff; this step doesn't change that.

Losses follow the same rule. The ordinary copies' reference excludes only the
returns the tail actually copied. Returns skipped for lack of recipients stay
in the reference. Whether losses rise or fall compared with `whole_tax_file`
depends on which returns leave. The survey half holds no losses because its
ASEC gains amount (`CAP_VAL`) is never negative.
Under the cutoff, a loss of one term gives a gain of the other that much more
room.

`--puf-gains-level whole_tax_file` turns the step off and leaves the gains as
the pin set them. The default is `rest_of_tax_file`. Route A passes a level that
its `PUF_GAINS_LEVEL` names, and a Modal plan one that its `puf_gains_level`
option names.
The pool builder doesn't take the step. The tail manifest has schema version 5
and names the level (`gains_level`). It has an `ordinary_copies` section where the
step ran, and none where it didn't. Under both settings the stage's record gives the setting
(`gains_level`) and `gains_by_half`: for the survey half, the ordinary copies,
the tail copies and the whole file, the gains and losses, the weighted returns
with each, the dollars and records above the cutoff, and how many records hold
half of those dollars.

## Receipts

- The donor build summary's `donor_aging` entry gives, for each group and
  leg, the basis, the record count, the donor's weighted level per carrier
  before and after aging, the factor and, for an anchor, the published
  level and its feed row. For a signed leg, it also gives each sign's record
  count, weighted carriers and level per carrier before and after aging, and
  the review mark. It also gives each follow rule's base and the gate's match
  shares.
- The pin records each sign's status in the finalization diagnostics.
  For a pinned sign with at least 10 regular donors and 10 copies of that
  sign, it also gives the factor, the ratio of the copies' level to the
  donor's before the pin and the copies' carrier rate. Only `donor_aging`
  gives the donor's levels.
- The `schedule_c_by_sign` entry gives weighted returns and signed dollars
  for negative, zero and positive totals before bounds and after the pin.
  Each copy counts once. The final total includes the head and spouse.
  The entry withholds both stages unless the pin discloses both signs and
  each sign has at least ten copies of positive weight at both stages.
- The same sink records `capital_gains_by_sign` for the copies before
  and after finalization. It gives only weighted return counts for
  negative, zero and positive short-term, long-term and net amounts.
  The final counts use the head and spouse only. If either sign of a
  term misses the pin's floor, the entry marks all three counts for
  that term and the net as withheld at both stages. It also withholds
  counts when the donor bank lacks the information to check the floor.

In `donor_aging`, record counts below 10 are banded (`<3`, `3-9`). A leg
with fewer than 10 records has its levels withheld, and so has its factor
unless the factor is an index, which does not depend on the donor. Where one
sign of a signed leg has fewer than 10 records, the receipt withholds both
signs' levels and the other sign's count, because the leg's own count and
level would give the small sign back by difference. The synthetic records
that replace the PUF's aggregate rows age with the regular records, but they
do not count toward the floor of 10, so a cell of them alone shows no level.

## Adding a donor column

A new donor output must have a declaration, or the donor build refuses it.
Choose one:

1. Add it as a member of an existing group, if SOI publishes it inside that
   group's line.
2. Add a group with an anchor leg that names the feed's SOI measures of
   amount and returns, or an index leg with the level the donor's file
   carries and a gate check against the TY2015 source. An anchor can also
   declare a carried factor and check the source before aging.
3. Add a follow rule that names its base.
4. Declare it unaged and give a reason. Use `structural` for flags and years.
   Use `replaced` only if a later stage overwrites the column. Name that
   stage in `stage`.

Then run `tests/engine_free/us/test_us_puf_donor_aging.py` and
`tests/engine_free/shared/test_donor_aging.py`. The build refuses an anchor
whose row the feed does not have. Give such a column an index leg until the
feed adds the row, then move it to the anchor.
