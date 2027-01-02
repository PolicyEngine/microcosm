# The main-home purchase probability (microcosm#1521, workstream 6)

Until this change the spine marked 3.85% of households as this year's buyers
at random, and 38.4% of households as first-time buyers, whatever their home,
age or region (`frs_household_draws`). So the households that paid stamp duty
land tax (SDLT) on a home were a flat sample of all households, renters
included.

The `property_purchases` spine stage now gives each owner household two rates
and draws the two purchase flags from them (María's ruling of 18 December
2026: the new draw replaces the flat flag):

| Column | What it is |
| --- | --- |
| `main_residence_purchase_probability` | The chance that the household buys its home in a year |
| `main_residence_first_purchase_share` | The share of such purchases that are first purchases |
| `property_purchased` | True where the household's identity-keyed uniform is below its probability |
| `main_residential_property_purchased_is_first_home` | True where a second identity-keyed uniform is below its share |

The release holds one purchase flag. Two views of a reform then come from one
stage:

- **This year's buyers.** The engine reads the two flags, as before:
  `main_residential_property_purchased = main_residence_value ×
  property_purchased`.
- **The annualised charge.** Outside the engine, expected SDLT on the home is

  ```
  probability × (share × the charge as a first-time buyer
                 + (1 − share) × the charge as any other buyer)
  ```

  with both charges on `main_residence_value`. The release keeps the two
  rates as allowed extra columns for this (`uk_export_surface` in
  `uk/checks.json`). No engine variable reads them.

## Where it runs

The main home is the third purchase kind of the `property_purchases` stage
(`uk_runtime.property_purchases`), beside additional dwellings and
non-residential property. The rule is in `uk_runtime.purchase_probability`.

The stage runs after `high_value_home_support`, the last stage that writes
`main_residence_value`, and before the weight solve. It runs on the national
line and on the dense line.

**Weights.** The rates divide HMRC's purchases by the weighted owners, so they
depend on the weights. The stage fits them within each geographic clone, at
the clone count times the spine's design weights, as it fits its other kinds
(microcosm#1815). So each clone's expected purchases meet HMRC's, and clone
0's rates are those of a one-clone spine.

**The solve.** The `obr.sdlt` target binds on the SDLT of the drawn buyers, so
the weight solve reads the new flag and moves with it. The engine charges that
SDLT at the calibration year's schedule (2025), not at the tables' (see
[known limits](#known-limits)). The solved weights are not the weights of the
fit. A report after the solve measures the drift (see
[the report after the solve](#the-report-after-the-solve)).

**What no longer exists.** `frs_household_draws` writes the Warm Home Discount
uniform only. The flat rates `property_purchase_rate` and
`first_time_buyer_rate` are gone from `uk/take_up_contract.json`.

## The facts

HMRC's Annual Stamp Tax Statistics, 2024 to 2025 edition, from the pinned
Chronicle feed:

| Table | What it gives | Vendored in |
| --- | --- | --- |
| 7 | Individuals' residential purchases by price band and the first-listed purchaser's age band | `hmrc_stamp_tax_purchaser_facts.json` |
| 5a | Every buyer's residential transactions and receipts by price band and region | `hmrc_stamp_tax_purchaser_facts.json` |
| 9a, 9d | First Time Buyers' Relief claims by region and by age band | `hmrc_stamp_tax_purchaser_facts.json` |
| 6b, 8a | The higher rates on additional dwellings, and individuals' transactions and receipts | `hmrc_stamp_tax_facts.json`, the file of the stage's two other kinds |

`tools/vendor_uk_ledger_facts.py` writes both files from the register
(`uk/ledger_fact_vendor_selections.json`). The stage checks both files against
the feed pin before it reads a row. The households' part of the higher rates
is the stage's own allocation (`property_purchase_targets_from_rows`), so the
main home and the additional dwellings cannot disagree.

The tables are mapped to the build period 2024, as the stage maps its other
tables.

## The probability

Within a price band, a household's probability is an age factor × a region
factor. The factors are fitted by raking, so that the expected purchases
(weight × probability) reproduce Table 7's purchases by age band and Table
5a's regional shares at the same time. The shared module
`microcosm.build.margin_rates` does the fitting; it carries no UK detail.

A household's age band is its reference person's (`is_household_head`; the
oldest person where no one is flagged). Its region is its own. Its price band
is the band of `main_residence_value`.

The stated assumptions:

1. Within a price band, the age effect is the same in every region.
2. Table 5a counts every buyer. Its regional shares of a price band's
   transactions are taken as individuals' shares too.
3. Purchases whose age HMRC does not know have the known ages' mix in their
   price band.
4. Table 7 counts individuals' purchases of additional dwellings. They are
   taken out band by band, at the stage's household figure, and are assumed
   to have the age and region mix of all purchases in the band. The
   probability is then the main home's alone.
5. The home's value today stands for the price at purchase.

**Pooling.** An age band or a region keeps a factor of its own in a price band
only where 30 or more distinct source households carry it
(`MINIMUM_SOURCE_HOUSEHOLDS`). A copy of a household adds no support. An age
band without support merges with the next age band, until each group has
support. The regions without support form one pool, which also takes the
purchases HMRC withholds for a region.

**Cap.** A probability above 1 is cut to 1 (`PROBABILITY_CAP`). The stage's
report counts the households cut.

**Wales and Scotland.** HMRC's tables cover England and Northern Ireland. But
the engine's LBTT and LTT read the same purchase flag as its SDLT, so a zero
there would leave Scotland and Wales with no purchase. An owner there takes
the weighted mean probability of the England-and-Northern-Ireland owners of
its price band and age band (of its price band, where no such owner has its
age band), and the first purchase share of its age band likewise
(`OUTSIDE_SDLT_REGIONS`). The stage's other kinds also apply the rule fitted
in England and Northern Ireland everywhere. No LBTT or LTT table is fitted.

**Zeros.** A household takes 0 for both rates, and so never buys, when it
rents, owns a home below HMRC's £40,000 floor, or has no person with an age.

## The first purchase share

Tables 9a and 9d count claims to First Time Buyers' Relief. In 2024-25 a
first-time buyer owed nothing at or below £250,000 with or without the relief,
and the relief stopped at £625,000. So the claims cover first purchases above
£250,000 and up to £625,000 (`FIRST_PURCHASE_CLAIM_WINDOW`).

The share is an age factor × a region factor, fitted so that the expected
first purchases of the homes in that window (weight × probability × share)
reproduce both tables. Every eligible household takes the share of its age
band and region, whatever its home's value:

- at or below £250,000 the tables do not observe the share, so the share
  fitted in the window stands in for it. No SDLT was due there in 2024-25. The
  calibration year's schedule does charge those homes, so the stand-in share
  decides who pays there (see [known limits](#known-limits));
- above £625,000 the relief does not apply, so the share changes no charge
  there under 2024-25 rules.

A share above 1 is cut to 1, and the report counts the households cut.

## The draws

```
property_purchased = uniform(household id, "property_purchased") < probability
main_residential_property_purchased_is_first_home
    = uniform(household id, "main_residential_property_purchased_is_first_home") < share
```

Both uniforms are `stable_identity_uniforms` at seed 0. They are the streams
of the flat draws they replace, so a household keeps its uniform. The two
streams are independent, so among the buyers of a cell the expected share of
first purchases is the cell's share. A household that does not buy keeps its
first purchase flag; the engine reads that flag only with a purchase.

Each household draws on its own id at this stage. A copy that an earlier stage
made, which before took its source household's flags, now has a draw of its
own.

The draw is independent for each household. It is not count-controlled, so the
drawn buyers of a cell differ from the expected ones by sampling noise. The
stage's report gives the drawn buyers beside the expected ones.

## What the stage refuses

Before it computes a rate, the stage refuses:

- a household table that already holds one of its six output columns;
- a table without `tenure_type` or `main_residence_value`, or a person table
  without `age` or `is_household_head`;
- a manifest whose `main_residence` block differs from the module's constants
  (`main_residence_operation_parameters`), so the reviewed operation and the
  code cannot drift apart;
- vendored facts that differ from the feed pin, or that leave a price band
  without main-home purchases.

## The gates

**The take-up check moves with the flags, and it is a diagnostic.** The stage
gate that held the two flat flags near their contract rates is now
`uk_stage_property_purchases_take_up_signal` (it was
`uk_stage_frs_household_draws_take_up_signal`). Its bound does not change: a
flag should vary, and its weighted share should be within 0.05 of its target.
The target is now the weighted mean of the rate the flag is drawn from, at the
same weights.

By María's ruling of 21 December 2026 the check records what it finds and
blocks nothing:

- the stage gate's criticality is `diagnostic`;
- the terminal gate `uk_take_up_signal` measures the same two flags at the
  calibrated weights and names them in its `diagnostic_outputs`. It lists what
  would have failed under each flag's `diagnostic_findings`, and never fails
  on them. It still blocks on every other flag.

**The fit to HMRC's tables blocks nothing.** The stage's evidence carries the
fit's report under `main_residence`. No gate reads it. The blocking gate
`uk_stage_property_purchases_fit` still judges the two other kinds only.

## The report after the solve

The dense line composes one more node after the calibrated gates and the
household land leaf: `uk.full.main_residence_purchase_report`
(`uk_runtime.purchase_report_leaf`). It writes no column and changes no
weight. It writes `uk.full.main_residence_purchase_report.report.json` in the
run directory.

The report reads the two rates and the two flags on the solved frame and
compares them with HMRC's tables at the solved weights. Its checks are
report-only: each states its threshold in `CHECK_THRESHOLDS` before any run,
each ends in a status (`within`, `outside`, `measured` or `not_evaluated`),
and none stops a build or its publication.

| Check | Compares | At the stage's weights | At the solved weights |
| --- | --- | --- | --- |
| `purchases_by_price_band` | Expected purchases with Table 7's, without the additional dwellings | 0.1% | 10% |
| `purchases_by_price_band_and_age` | The same, by age band | 0.1%, over the age bands that keep their own factor | measured only |
| `purchases_by_price_band_and_region` | Expected purchases with Table 5a's shares of the same purchases | 0.1%, over the regions that keep their own factor | measured only |
| `expected_receipts_by_price_band` | Expected main-home SDLT with individuals' receipts (Table 8a) less the households' receipts on additional dwellings | not evaluated | 25% per band, 10% in total |
| `expected_receipts_by_region` | Expected main-home SDLT with Table 5a's regional receipts at individuals' main-home share of each price band | not evaluated | 25% per region, 10% in total |
| `expected_against_realised_draw` | Total expected main-home SDLT with the drawn buyers', at the same weights and schedule | not evaluated | measured only |
| `expected_sdlt_below_claim_window` | Expected main-home SDLT in the price bands at or below the claim window, at the calibration year's schedule: with the fitted share, with no first purchase and with first purchases only | not evaluated | measured only |

At the stage's weights the purchases hold by construction where nothing is
pooled or capped, so the first three checks test the fit. At the solved
weights they measure how far the solve moved the weights of each cell. The
receipts hold at neither. They test the top of the home value distribution and
the first purchase share.

**With and without the additional dwellings.** Each price band's row gives
HMRC's purchases twice: the main home's (`published_purchases`) and Table 7's
before the additional dwellings are taken out
(`published_purchases_with_additional_dwellings`). So the report shows how far
the main-home figure rests on that allocation (see
[known limits](#known-limits)).

Two limits of the receipts reference:

- Table 6b's receipts on additional dwellings are before refunds of the
  surcharge, so the main-home reference is a little low.
- At or below £250,000 the reference is not positive (no main-home SDLT was
  due there in 2024-25), so that band is not compared.

**The charges.** The receipts checks charge each home at the engine's
main-home SDLT schedule for 2024
(`gov.hmrc.stamp_duty.residential.purchase.main`), which the kernel reads at
run time through `uk_runtime.sdlt_main_home_charges`. No rate is copied into
Microcosm. The check `expected_sdlt_below_claim_window` charges at the same
node's schedule for the calibration year, which the dense line passes to the
leaf; that is the schedule the solve's SDLT target is charged at.
`tests/engine/uk/test_uk_sdlt_main_home_charges.py` holds the schedule's
arithmetic to the engine's own variable, at both years. The spine stage reads
no engine, so its report does not evaluate these checks. If the engine gives
no schedule after the solve, the checks that need it read `not_evaluated` and
the report says why.

**Refusals.** The dense line refuses a population without a column the report
reads when the graph is composed, before any node runs. Only a request with
`--allow-no-household-land` builds without the report, and the request's
bindings record it. The test stand-ins pass that flag. The national line does
not compose the report, as it does not compose the land leaf.

## Disclosure control

Neither report holds a household's value.

- Every count is of distinct source households, over every row of positive
  weight, and is banded (`receipt_counts.rounded_count`): `<3`, `3-9`, then
  rounded.
- Every weighted figure covers one set of rows, the reported ones. A price
  band, a region or a regional receipts cell that one or two source households
  carry is set aside, and again among the rows left until none is. So each
  table breaks down the same rows, no total holds a cell that another table
  withholds, and two figures differ only by rows that three or more source
  households carry. `households.not_reported` counts the eligible households
  set aside.
- The drawn buyers' figures are withheld where one or two source households
  carry them.
- The three figures of `expected_sdlt_below_claim_window` cover the reported
  rows of whole price bands. They are withheld together where one or two
  source households carry a part that tells two of them apart, or that tells
  them from the same rows' figure at the facts' schedule.
- The margin checks give a count of cells and the largest gap. They give no
  cell's figure. With more than one clone the stage's report gives clone 0's
  figures and, over the clones, the largest gap and the largest deviation of
  the drawn buyers.

## What moves, and what a build needs

- **The spine.** `property_purchases` and every stage after it re-key. The two
  flags move for every household.
- **The solve.** `obr.sdlt` binds on the new buyers, so the weights move. The
  change enters a build only when it is on main before that build's spine. A
  rerun that reuses a solve cannot carry it.
- **Other engine variables.** LBTT and LTT read the same flag, so they move
  too. So does the Lifetime ISA withdrawal charge, which reads the purchase.
- **Input-mass parity.** The release gate `uk_input_mass_parity` compares each
  input's weighted total with the current build of the same line. The two
  flags' totals move: the purchase flag's share is now HMRC's main-home
  purchases over all households, and the first purchase flag's share is the
  mean share of purchases that are first purchases, and 0 for a household that
  cannot buy, so it leaves the flat 38.4% by design. No run has measured the
  move yet.
- **The Enhanced FRS parity reference** (`uk/efrs_parity_reference.json`)
  still holds the flat draws' shares. It belongs to a manual tool
  (`tools/verify_uk_spine_parity.py`) that no gate and no build runs, so this
  change does not sign it again.
- **Pins.** `uk/checks.json`, the spec, the take-up contract, the vendoring
  register, the release input coverage manifest, the H2 spine fixture and the
  gate battery's digests in `microcosm.data.contract` all move.

After a build that has the change, a change to the report's own modules
(`purchase_report_leaf`, `sdlt_main_home_charges`) re-keys the report only, and
a `--require-solve-reuse` rerun reuses the solve. No solve module reaches the
report leaf through any chain of imports
(`test_no_solve_module_reaches_a_post_solve_leaf`). A change to
`purchase_probability` or `margin_rates` re-keys the spine stage and the solve.

## What it holds

- `tests/engine_free/shared/test_margin_rates.py`: the fitting and pooling
  rules, as property tests.
- `tests/engine_free/uk/test_uk_purchase_probability.py`: the rates are rates
  of the eligible owners, with one value per price band, age band and region;
  expected purchases never exceed HMRC's; a copy of a household adds no
  support and moves no rate; the report's disclosure rule; the checks judge
  nothing; each clone is fitted on its own and each flag is its household's
  uniform below its rate; the report leaf changes no weight and writes no
  column; the refusals at composition; the release accepts each rate only as
  an allowed extra column.
- `tests/engine_free/uk/test_uk_property_purchases.py`: the stage's operations,
  its refusals and its evidence.
- `tests/engine_free/uk/test_uk_take_up_gate.py`: the two flags' target is the
  weighted mean of their stored rates, at the stage and at the terminal gate.
- `tests/engine_free/uk/test_uk_full_build_preparation.py`: the packaged dense
  line composes the report, after the land leaf and outside the solve's
  sub-graph.
- `tests/engine/uk/test_uk_sdlt_main_home_charges.py`: the schedule against
  the installed policyengine-uk.

## Known limits

The review of microcosm#2225 raised these three. María ruled on each on 21
December 2026: the note states them and the report measures the first and the
third.

**1. The first purchase share at or below £250,000 decides baseline SDLT.**
The release's year is 2025, and the engine's 2025 schedule is the one in force
from 1 April 2025: other buyers pay 2% from £125,000, and first-time buyers pay
nothing up to £300,000 (the relief stops at £500,000). The `obr.sdlt` target
binds at that schedule. So between £125,000 and £250,000 the share decides who
pays, up to £2,500 a purchase.

The 2024-25 tables do not observe the share there, and the share fitted on
£250,001 to £625,000 stands in. It is probably too low for the cheaper homes,
so SDLT on them is probably too high. HMRC's 2025 to 2026 edition shows the
size of what the 2024-25 claims miss: the claims rose 79% from 155,400, and
the relief went from 15% to 28% of residential transactions, partly because
first-time buyers between £125,000 and £250,000 now need the claim
([HMRC's commentary](https://www.gov.uk/government/statistics/uk-stamp-tax-statistics/annual-stamp-tax-statistics-2025-to-2026-commentary)).

The report after the solve gives the size on a real build:
`expected_sdlt_below_claim_window` charges those homes at the calibration
year's schedule with the fitted share, with no first purchase and with first
purchases only. The 2025-26 edition's claims run from £125,001 to £500,000, so
a move to it observes most of the range.

**2. 2024-25 holds purchases that buyers brought forward.** Buyers completed
in March 2025, ahead of the threshold changes of 1 April 2025; HMRC's monthly
property transactions show the peak in March and the fall in April, and its
2025 to 2026 edition says that year's 4% fall in residential transactions
could be due to it. So Table 7's purchases and the relief claims are probably above a steady
year's, and both rates with them. The level of SDLT does not follow from the
rates: `obr.sdlt` holds it to OBR's figure. The 2025-26 edition has the
opposite dip, so neither year is a steady one.

**3. The main-home purchases rest on the allocation of additional dwellings.**
The stage's note says that its allocation of the higher rates' transactions to
households probably overstates households' purchases. The main home takes
those purchases out of Table 7 band by band, so an overstatement there lowers
the main-home probability. The share taken out, from HMRC's 2024-25 tables
and the stage's allocation:

| Price band | Table 7's purchases | Taken out | Main home | Share taken out |
| --- | ---: | ---: | ---: | ---: |
| £250,000 or less | 388,106 | 65,376 | 322,730 | 16.8% |
| £250,001 to £500,000 | 374,549 | 53,500 | 321,049 | 14.3% |
| £500,001 to £1m | 134,562 | 24,238 | 110,324 | 18.0% |
| £1m to £1.5m | 17,656 | 4,671 | 12,985 | 26.5% |
| £1.5m to £2m | 5,389 | 1,763 | 3,626 | 32.7% |
| Over £2m | 4,878 | 2,292 | 2,586 | 47.0% |
| All | 925,140 | 151,840 | 773,300 | 16.4% |

These figures do not depend on the spine. The dependence is largest above £1
million, where the homes are 2.5% of the main-home purchases and pay 40% of
the main-home receipts. The report gives both purchase figures for each price
band.

## Not in this change

- LBTT and LTT tables: owners in Scotland and Wales take the mean of the
  fitted owners, not a rate fitted to Revenue Scotland's or the Welsh Revenue
  Authority's figures.
- Non-residential SDLT and additional dwellings, which keep their own rule in
  the same stage.
- Any engine change. No engine formula reads the two rates.
- A local turnover tilt: within a region, price band and age band, every area
  has the same probability.
- The 2025-26 edition of the tables, which HMRC published on 11 December
  2026. The thresholds changed on 1 April 2025, so the claim window and the
  charges' period move with it.
- A draw that controls the number of buyers in a price band, and a target on
  expected SDLT in place of the drawn buyers'. María's ruling of 21 December
  2026 keeps the draw and the target, and decides after a build has measured
  `expected_against_realised_draw`.
