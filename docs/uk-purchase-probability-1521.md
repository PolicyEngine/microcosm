# The main-home purchase probability (microcosm#1521, workstream 6)

The spine marks 3.85% of households as this year's buyers at random
(`frs_household_draws`). So a household's stamp duty land tax (SDLT) on its
home is all or nothing, and a reform's cost by area or by income depends on
which households the draw picked.

`uk_runtime.purchase_probability` gives each owner household in England and
Northern Ireland two rates:

- `main_residence_purchase_probability`: the chance that the household buys
  its home in a year;
- `main_residence_first_purchase_share`: the share of such purchases that are
  first purchases.

Expected SDLT on the home is then

```
probability × (share × the charge as a first-time buyer
               + (1 − share) × the charge as any other buyer)
```

with both charges on `main_residence_value`. The columns are inputs for a
later engine formula; no engine variable reads them today.

The flat draw (`property_purchased`,
`main_residential_property_purchased_is_first_home`) and the `obr.sdlt`
target do not change, so the weight solve does not move.

## Where it runs

The node is `uk.full.purchase_probability`
(`uk_runtime.purchase_probability_leaf`). The dense build composes it after
the calibrated gates and the household land leaf, and before the export.
Both columns are functions of the solved weights: the probability divides
HMRC's purchases by the frame's weighted owners. So the leaf runs after the
solve, and it is no ancestor of `uk.full.gates.calibrated`.

The leaf writes the two columns on the solved frame. It changes no weight
and no column already there. The release keeps both as allowed extra columns
(`uk_export_surface.allowed_extra_columns` in `uk/gates.json`).

The national line does not compose the leaf, as it does not compose the land
leaf: its graph has no export-preparation node. The leaf reads no area
column, and a one-clone spine carries every column it reads, so the national
line can carry the two columns once its graph composes the leaf after its
gates.

## The facts

HMRC's Annual Stamp Tax Statistics, 2024 to 2025 edition, from the pinned
Chronicle feed:

| Table | What it gives | Vendored in |
| --- | --- | --- |
| 7 | Individuals' residential purchases by price band and the first-listed purchaser's age band | `hmrc_stamp_tax_purchaser_facts.json` |
| 5a | Every buyer's residential transactions and receipts by price band and region | `hmrc_stamp_tax_purchaser_facts.json` |
| 9a, 9d | First Time Buyers' Relief claims by region and by age band | `hmrc_stamp_tax_purchaser_facts.json` |
| 6b, 8a | The higher rates on additional dwellings, and individuals' transactions and receipts | `hmrc_stamp_tax_facts.json`, the property purchases stage's file |

The new file is separate from `hmrc_stamp_tax_facts.json` so that the
`property_purchases` spine stage, which pins that file's bytes, is not
re-keyed. `tools/vendor_uk_ledger_facts.py` writes both from the register
(`uk/ledger_fact_vendor_selections.json`). The households' part of the
higher rates is the property purchases stage's own allocation
(`property_purchase_targets_from_rows`), so the two modules cannot disagree.

The tables are mapped to the build period 2024, as the property purchases
stage maps them.

## The probability

Within a price band, a household's probability is an age factor × a region
factor. The factors are fitted by raking, so that the frame's expected
purchases (weight × probability) reproduce Table 7's purchases by age band
and Table 5a's regional shares at the same time. The shared module
`microcosm.build.margin_rates` does the fitting; it carries no UK detail.

A household's age band is its reference person's (`is_household_head`; the
oldest person where no one is flagged). Its region is its own. Its price
band is the band of `main_residence_value`.

The stated assumptions:

1. Within a price band, the age effect is the same in every region.
2. Table 5a counts every buyer. Its regional shares of a price band's
   transactions are taken as individuals' shares too.
3. Purchases whose age HMRC does not know have the known ages' mix in their
   price band.
4. Table 7 counts individuals' purchases of additional dwellings. They are
   taken out band by band, at the property purchases stage's household
   figure, and are assumed to have the age and region mix of all purchases
   in the band. The probability is then the main home's alone.
5. The home's value today stands for the price at purchase.

**Pooling.** An age band or a region keeps a factor of its own in a price
band only where 30 or more distinct source households carry it
(`MINIMUM_SOURCE_HOUSEHOLDS`). A copy of a household adds no support. An age
band without support merges with the next age band, until each group has
support. The regions without support form one pool, which also takes the
purchases HMRC withholds for a region.

**Cap.** A probability above 1 is cut to 1 (`PROBABILITY_CAP`). The report
counts the households cut.

**Zeros.** A household takes 0 for both columns when it lives in Wales or
Scotland (SDLT does not apply there), rents, owns a home below HMRC's
£40,000 floor, or has no person with an age.

## The first purchase share

Tables 9a and 9d count claims to First Time Buyers' Relief. In 2024-25 a
first-time buyer owed nothing at or below £250,000 with or without the
relief, and the relief stopped at £625,000. So the claims cover first
purchases above £250,000 and up to £625,000 (`FIRST_PURCHASE_CLAIM_WINDOW`).

The share is an age factor × a region factor, fitted so that the expected
first purchases of the homes in that window (weight × probability × share)
reproduce both tables. Every eligible household takes the share of its age
band and region, whatever its home's value:

- below the window the tables do not observe the share, so the share fitted
  in the window stands in for it; no SDLT is due there in 2024-25, but a
  reform that charges those homes reads it;
- above £625,000 the relief does not apply, so the share changes no charge
  there under 2024-25 rules.

A share above 1 is cut to 1, and the report counts the households cut.

## What it refuses, before any node runs

The dense line refuses these when the graph is composed:

- a population without a column the leaf reads (the home's value, region
  and tenure, the source household, each person's age and reference person
  flag). Without the refusal the export would carry neither column and
  still pass every gate, because the columns are allowed extra ones. Only a
  request with `--allow-no-household-land` builds without the leaf, and the
  request's bindings record it. The test stand-ins pass that flag;
- a reference person flag that is not boolean;
- facts without digests, or facts that leave a price band without main-home
  purchases.

The node binds the digests of both vendored files, every parameter and the
engine's identity. The kernel loads the packaged facts and refuses facts
whose digests differ from the node's.

## The report and its checks

The leaf writes `uk.full.purchase_probability.report.json` in the run
directory. Its checks are report-only: each states its threshold in
`CHECK_THRESHOLDS` before any run, each ends in a status (`within`,
`outside`, `measured` or `not_evaluated`), and none stops a build.

| Check | Compares | Threshold |
| --- | --- | --- |
| `purchases_by_price_band_and_age` | Expected purchases with Table 7's, without the additional dwellings, over the age bands that keep their own factor | largest relative gap 0.1% |
| `purchases_by_price_band_and_region` | Expected purchases with Table 5a's shares of the same purchases, over the regions that keep their own factor | largest relative gap 0.1% |
| `expected_receipts_by_price_band` | Expected main-home SDLT with individuals' receipts (Table 8a) less the households' receipts on additional dwellings | 25% per band, 10% in total |
| `expected_receipts_by_region` | Expected main-home SDLT with Table 5a's regional receipts at individuals' main-home share of each price band | 25% per region, 10% in total |
| `expected_against_realised_draw` | Total expected main-home SDLT with the flat draw's, at the same weights and schedule | none: measured only |

The purchases hold by construction where nothing is pooled or capped, so
the first two checks test the fit. The receipts do not hold by
construction. They test the top of the home value distribution and the
first purchase share.

Two limits of the receipts reference:

- Table 6b's receipts on additional dwellings are before refunds of the
  surcharge, so the main-home reference is a little low.
- At or below £250,000 the reference is not positive (no main-home SDLT was
  due there in 2024-25), so that band is not compared.

**The charges.** The receipts checks charge each home at the engine's
main-home SDLT schedule for 2024
(`gov.hmrc.stamp_duty.residential.purchase.main`), which the kernel reads at
run time through `uk_runtime.sdlt_main_home_charges`. No rate is copied into
Microcosm. `tests/engine/uk/test_uk_sdlt_main_home_charges.py` holds the
schedule's arithmetic to the engine's own variable. If the engine gives no
schedule, the columns are unchanged, the three receipts checks read
`not_evaluated`, and the report says why.

## Disclosure control

The report holds no household's value.

- Every count is of distinct source households, over every row of positive
  weight, and is banded (`receipt_counts.rounded_count`): `<3`, `3-9`, then
  rounded.
- Every weighted figure covers one set of rows, the reported ones. A price
  band, a region or a regional receipts cell that one or two source
  households carry is set aside, and again among the rows left until none
  is. So each table breaks down the same rows, no total holds a cell that
  another table withholds, and two figures differ only by rows that three
  or more source households carry. `households.not_reported` counts the
  eligible households set aside.
- The two margin checks give a count of cells and the largest gap. They
  give no cell's figure.

## Reruns

This change edits `uk/gates.json`, the vendoring register and
`country_package.json`, which are all in the solve fingerprint
(`uk_runtime.solve_scope`). So a `--require-solve-reuse` rerun cannot add
the leaf to a dense build made before this change: the first build that
carries the columns is a full build.

After a build that has the leaf, a change to the leaf's own modules
(`purchase_probability_leaf`, `purchase_probability`, `margin_rates`,
`sdlt_main_home_charges`) re-keys the leaf and the export only, and a
`--require-solve-reuse` rerun reuses the solve. No solve module reaches the
leaf through any chain of imports
(`test_no_solve_module_reaches_a_post_solve_leaf`). A change to the HMRC
facts needs a new register or feed pin, and those re-key the solve.

The spine is not re-keyed: no spine stage reads the new file, and
`hmrc_stamp_tax_facts.json` is byte-identical.

## What it holds

- `tests/engine_free/shared/test_margin_rates.py`: the fitting and pooling
  rules, as property tests.
- `tests/engine_free/uk/test_uk_purchase_probability.py`: the columns are
  rates of the eligible owners only, with one value per price band, age
  band and region; expected purchases never exceed HMRC's; a copy of a
  household adds no support and moves no rate; the report's disclosure
  rule; the checks judge nothing; the leaf changes no weight and no column;
  the refusals at composition; the release accepts each column only as an
  allowed extra one.
- `tests/engine_free/uk/test_uk_full_build_preparation.py`: the packaged
  dense line composes the leaf, after the land leaf and outside the solve's
  sub-graph.
- `tests/engine/uk/test_uk_sdlt_main_home_charges.py`: the schedule against
  the installed policyengine-uk.

## Not in this change

- A keyed draw of this year's buyers from the probability (a later change).
- LBTT and LTT: households in Scotland and Wales take 0.
- Non-residential SDLT and additional dwellings.
- Any engine change. No engine formula reads the columns yet.
- A local turnover tilt: within a region, price band and age band, every
  area has the same probability.
- The 2025-26 edition of the tables. The thresholds changed on 1 April
  2025, so the claim window and the charges' period move with it.
