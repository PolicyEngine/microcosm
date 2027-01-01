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
refund: the anchor corrects the level per carrier, not that count. Three
deductions stay on the index. Table 1.4's
student loan interest deduction is of TY2023, in the federal payment pause
(interest started again on 1 September 2023), so an anchor would carry the
pause's level into the build year (ruled 17 December 2026). The column moves
to its anchor when the feed has a tax year outside the pause. The educator
expense and health savings account deductions have no feed line: the IRS
combines some of their Table 1.4 cells to prevent disclosure, so Chronicle
does not read them (PolicyEngine/chronicle#497).

A signed leg ages a record's profit and its loss by one factor. Schedule C and
rent and royalty take it from Historic Table 2's net of income less loss.
Where that net is small next to the gross amounts, a small difference in the
donor's mass on either sign moves the factor a lot. So the receipt gives each
sign's level per carrier before and after aging, and marks an anchor or
residual factor outside 0.5 to 2 for review. The mark does not stop the build.
When Table 1.4's income and loss lines for these groups reach the feed
(PolicyEngine/chronicle#346), the groups move to separate `pos` and `neg`
anchors, as partnership and S corporation income have.

A column outside every group *follows* group members: it takes the record
factor of its base (a derived column keeps its ratio to its base), the sum of
its components each aged by its own base, or the ratio of a base sum's
positive part after and before aging. Flags and years are *structural* and are
not aged. A column that a later stage writes on the PUF arm is *replaced*,
with the stage named.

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

## The donor-level pin

After placement and sparsification, finalization pins the PUF arm's level
per carrier to the aged donor's, by sign leg, for every amount output. A
donor record is a return, so the arm's amount for a tax unit is what its head
and spouse hold, or what everybody holds for tuition. The pin neither counts
nor moves a dependent's own amounts (microcosm#2105). Social Security (four
columns), taxable pensions (two) and self-employment income with its SSTB
share are joint units. The pin runs before the CPS Social Security restore
(#1178). A leg that the donor lacks goes to zero on the arm.
A leg that the arm lacks stays as it is, and the receipt records it. The
primary PUF execution config (schema 8) binds the pin's identity, so a pool
built without the pin, or with the pin that read everybody (schema 7), does not
pass the late-resource check.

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
section is about `rental_income` alone. The local-area release repeats the step
on its ACS returns, with the finished national base in the tax file's place
([step 1 of its build](us-county-files-final-build.md)).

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

Losses follow the same rule, and with it the file holds less of them than the
donor does. The survey half holds none, because the ASEC amount behind its gains
(`CAP_VAL`) is never negative, and finalization leaves the ordinary copies no
long-term losses. The step also takes the copied returns' short-term losses off
the ordinary copies, so the file's short-term losses end lower than under
`whole_tax_file`.

`--puf-gains-level whole_tax_file` turns the step off and leaves the gains as
the pin set them. The default is `rest_of_tax_file`. Route A passes a level that
its `PUF_GAINS_LEVEL` names; a Modal plan can't, so a Modal base has the default.
The pool builder doesn't take the step. The tail manifest has schema version 3
and an `ordinary_copies` section where the step ran, and version 2 without the
section where it didn't. Under both settings the stage's record gives the setting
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
- The finalize diagnostics sink gives the pin's receipt for each unit and
  leg: its status, its factor, the arm's level over the donor's before the
  pin and the arm's carrier rate. It gives no donor level or donor carrier
  rate, so the `donor_aging` entry is the one place that gives the donor's
  levels, under the rule below.

Both are aggregates. Record counts below 10 are banded (`<3`, `3-9`). A leg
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
   carries and a gate check against the TY2015 source.
3. Add a follow rule that names its base.
4. Declare it unaged, with its kind (`structural` or `replaced`) and a reason.

Then run `tests/engine_free/us/test_us_puf_donor_aging.py` and
`tests/engine_free/shared/test_donor_aging.py`. The build refuses an anchor
whose row the feed does not have. Give such a column an index leg until the
feed adds the row, then move it to the anchor.
