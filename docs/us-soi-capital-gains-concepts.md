# SOI capital-gains concepts and the rebase control

`capital_gains_gross` targets come from three IRS SOI products that count
different populations under the same measure ids (`net_capital_gains_returns`,
`net_capital_gains_amount`). This page records what each one counts, which
one the model measures, and how `fiscal_targets.py` combines them
(microcosm#1035).

## What each table counts

| Source | Columns | What it counts |
|---|---|---|
| Table 1.4 (`23in14ar.xls`) | col 37 / 38, "Sales of capital assets reported on Form 1040, Schedule D: Taxable net gain" | Schedule D returns that net to a gain, and that gain |
| Table 1.4 | col 39 / 40, "Taxable net loss" | Returns with a deductible net loss, and the loss after the $3,000 limit ($1,500 if married filing separately) |
| Table 1.4 | col 35 / 36, "Capital gain distributions reported on Form 1040" | Returns that report only distributions, without Schedule D |
| Historic Table 2 (`22in55cmcsv.csv`, `23in55cmcsv.csv`), congressional-district file (`22incd.csv`, `23incd.csv`) | N01000 / A01000 | "Number of returns with net capital gain (less loss)" and its amount, at Form 1040 line 7 (both documentation guides) |

Line 7 carries a Schedule D gain, a loss-limited Schedule D loss, or
distributions reported without Schedule D (2022 Form 1040 instructions, line
7, Exception 1). Columns 35, 37 and 39 are disjoint: Table 1.3 row 18, "Sales
of capital assets net gain", equals col 35 + col 37 exactly in TY2022 and
TY2023.

N01000 is the union of the three Table 1.4 populations:

| Tax year | HT2 US N01000 | Table 1.4 col 35 + 37 + 39 | Difference | HT2 A01000 vs col 36 + 38 − 40 |
|---|---:|---:|---:|---:|
| 2020 | 29,008,620 | 29,003,885 | +0.016% | −0.63% |
| 2021 | 32,996,180 | 33,076,998 | −0.244% | −0.29% |
| 2022 | 30,465,850 | 30,461,045 | +0.016% | −0.17% |
| 2023 | 29,481,840 | 29,434,188 | +0.162% | −0.28% |

In TY2022, col 37 (12,915,122) is 42.4% of N01000. The amounts are close
(A01000 is 1.4% below col 38), because distributions and capped losses are
small in dollars. The counts differ by 2.36x.

The congressional-district file covers a subset of HT2: it leaves out
territories, APO/FPO and foreign addresses and returns without a matched ZIP
code. Its US N01000 was 98.0% of HT2's in TY2022. In TY2023 the file has no
US row, and its districts sum to 29,233,660, 99.2% of HT2's N01000.

## What the model measures

The tax-file copies retain signed short-term and long-term amounts.
The survey supplies no losses. The IRS gain rows cover filers only.
For `capital_gains_gross`, the build sums the engine's `capital_gains`
within each filing unit. It counts units with a gain for col 37 and
adds their gains for col 38.

The CBO measure, `net_capital_gain`, adds positive net gains across
all tax units, including non-filers. Both gain measures include
dependents' own gains in the unit total. If a head loses $800 and a
dependent gains $1,000, the unit contributes $200 to the CBO measure
and, if it files, to the IRS gain amount.

Cols 39 and 40 use the engine's `limited_capital_loss` on filing units.
The deduction excludes dependents' amounts. The engine nets the
head's and spouse's gains, losses and distributions
before applying the filing status limit. Distributions on Schedule D are
already in long-term gains. Those reported without Schedule D enter
separately as `non_sch_d_capital_gains` (cols 35 and 36). The national
`net_capital_loss_returns` and `net_capital_loss_amount` targets activate
when their Table 1.4 rows arrive. Both stay at their published levels
in later build years. The deduction limit is fixed in dollars and the
return count stays fixed. N01000 spans all three routes and remains
broader than the gain count.

In 2023 CBO reported $981.4 billion. IRS gains plus distributions
without Schedule D totaled $975.5 billion, or $946.1 billion after
deductible losses. The build uses the existing gains concept and leaves
direct distributions separate. No existing column combines the two on
this basis. Subtracting full losses would depress measured gains further.

## How the targets combine

- **Controls.** The two pairs of `us/cross_grain_declarations.json` name the
  control: the Table 1.4 row of the model's concept
  (`irs_soi.taxable_net_capital_gains`), at country level over all returns.
  Since rows 1 to 3 of microcosm#1760 run in the one call of the operator,
  the compile reads it from the registry after latest-vintage selection, as
  for every pair, and two controls of one pair stop the compile. HT2 and
  congressional-district rows are never the control. Before, a function of
  the compile (`_rebase_stale_soi_capital_gains_distributions`) found the
  control in the facts by concept and period, and two different records at
  the winning period raised `AmbiguousSoiCapitalGainsControlError`.
- **Historic Table 2 rows** enter only as shares. The control of the state
  rows is derived: the Table 1.4 value times their share of the HT2 US
  total. The operator divides it among them, so each state row takes one
  factor and lands at the control's period. Each pair declares the two
  publisher concepts (`source_concept`, `control_concept`), and the compile
  checks each row's own (`ledger_source_concept`); the keys
  `soi_source_concept` and `soi_control_concept` went in microcosm#1760.
  With no control at or after the rows' own period, every line-7 row
  leaves, at every level ("no control, no target", `without_control:
  drop`), because a line-7 level would be a 2.36x mismatch. The HT2 US row,
  and every other national row of the line-7 concept, stop binding, because
  the control's own row owns the national concept. A line-7 row that took no
  factor in the call stops the compile.
- **Congressional-district rows** are not controls either. Each district
  row nests in its HT2 state row, after that row took the control's level:
  it is its share of its state's district rows times the state row, and it
  takes the state row's period, so the two age by one factor
  (microcosm#1760, one call of the operator in the compile). The file's own
  state and US rows leave. Before that call, each state and district row of
  the file was its share of the file's US row, scaled to the control
  (microcosm#1038, below). Every HT2 share row names its denominator, the
  HT2 US row, in `soi_share_total_source_record_id`.

The share step assumes that each state's share of line-7 returns equals its
share of Schedule D gain returns. No IRS state product publishes a gain-only
count, so this cannot be checked directly. AGI composition is one measurable
source of difference: weighting each state's HT2 N01000 by AGI class with
Table 1.4's gain share per class would move TY2022 state targets by −2.9% (WV)
to +4.3% (DC), with a median absolute change of 1.6% and no state beyond 5%.

## How the returns control drifted

The rebase used to keep the first fact among equal-period candidates. The
July pin listed Table 1.4 ty2023 first, so Build P rebased the 51 state
return counts onto 12,392,020 (factor 0.406751165649407; states summing to
12,289,836). The September re-pin (`consumer_facts_us_c5e5bf8`) sorts rows by
`aggregate_fact_key`, a content hash. There, the congressional-district US row
sorts first; it carries TY2022 data stamped ty2023 (PolicyEngine/chronicle#117).
It became the control (factor 0.97964), and the states summed to 29,599,604,
2.39x the national target of the same model quantity on the same surface. The
amount control happened to stay on Table 1.4, but reversing the feed would
have moved it to the congressional-district row (factor 0.92455 instead of
0.77190).

## Effect on the pinned feed

Compiled at 2024 with target aging and the packaged congressional-district
crosswalk, then narrowed to `national_state`:

| Targets | Before | After |
|---|---:|---:|
| 51 HT2 state return counts, sum | 29,599,604 | 12,289,836 |
| California | 3,774,052 | 1,566,997 |
| Texas | 2,108,705 | 875,540 |
| Florida | 2,093,099 | 869,060 |
| New York | 1,974,435 | 819,791 |
| National Table 1.4 return count (unchanged) | 12,392,020 | 12,392,020 |
| `national_state` registry | `d315c75804ef` | `65e4dde11c83` |

- All 60 HT2 return-count specs move by the same factor, 0.415202720927. That
  is the 51 state rows plus 9 congressional-district proxies, which are on
  `full` only.
- The 60 matching amount specs keep their values and gain only the two
  concept keys.
- No spec enters or leaves either surface, which keeps 32,842 compiled and
  5,694 on `national_state`.
- The state return counts are back at the Build P values; California's
  1,566,996.66 equals the July scorecard's.

On the 2026-10-04 `51aa40f` re-pin (#940), whose capital-gains cells are
identical, the same 60 values move by the same factor and the same 60 amount
specs gain only the concept keys: 33,250 compiled, 6,102 on
`national_state`, which goes from `e1f9906bf0e0` to `882f4764a248` (full
`f5bd921d6b21` to `f09571684885`).

`test_pinned_feed_no_soi_state_family_sums_past_its_national_target` holds
the invariant across all 63 SOI state families on the surface.

## Congressional-district rows on the full surface (microcosm#1038)

Since microcosm#1760 the district rows nest in their HT2 state rows (see
"How the targets combine" above), so the two families no longer split the
control in two ways: the district rows of a state add up to its HT2 state
row. On the e24e290e feed with the SOI rows of tax year 2023, the 429
district rows of the returns in 44 states sum to 0.974 of the Table 1.4
returns, and the 421 district rows of the amount in 42 states to 0.948 of
the amount. The rest is in the seven states that are at large on the source
plan (the 118th), whose state rows bind, in Arkansas and Iowa, whose amount
blocks are outside the band and whose state rows bind, and in the other
areas of HT2's US row. On the files of tax year 2022, 427 district rows of
each measure in 43 states summed to 0.969 and 0.957. This section is the
history of microcosm#1038.

The release tool's default `--target-surface` is `full`, which also carries
the congressional-district file's rows: a US row, 51 state rows and 436
current districts per measure. Before microcosm#1038 they compiled as line-7
levels onto `capital_gains_gross`. On the pinned feed, their states and their
districts each summed to 29,845,710 returns, 2.41x the national Table 1.4
target of 12,392,020 on the same surface. Their amounts summed to $1,522.2B
against $1,270.9B, 1.198x. The amount gap is mostly the file's TY2022 data
stamped ty2023 and aged from 2023. The count gap is the concept.

There were two ways to fix this. Option (a) rebases the rows as shares, like
the HT2 rows. Option (b) drops them with a reviewed exclusion. Microcosm#1038
takes (a):

- **The share assumption is already the HT2 one.** Each district's share of
  line-7 returns stands in for its share of Schedule D gain returns. AGI
  composition is the measurable source of difference. Reweighting each of the
  428 numbered districts' N01000 by AGI class with Table 1.4's per-class gain
  share moves its share by a median 2.1% (95th percentile 4.7%, largest
  CA-18 +9.7%). Amounts move by a median 0.5% (95th percentile 2.4%).
- **Dropping the rows would discard a much larger signal.** District
  capital-gains incidence varies far more than state incidence. N01000 per
  return runs from 8.3% to 31.5% between the 5th and 95th percentile
  districts, against 13.7% to 23.4% across states. Within a state, the
  district share left over after the district's AGI distribution has a log
  standard deviation of 0.227 for counts and 0.223 for amounts. The
  AGI-composition error of the share proxy is 0.024 and 0.009.
- **The rebased return counts agree with the HT2 state rows among the
  tightest of the pairs on `full`; the amounts are the loosest pair.** Both files' state rows
  stay on `full`. Each of the 45 measures they share pairs two state targets
  for every state. After dividing out each pair's common offset (coverage and
  aging, which differ by measure), the capital-gains return counts differ by
  a median 0.4% and at most 1.4%. The capital-gains amounts differ by a
  median 1.8% and up to 28% (Montana), 18% (West Virginia) and 17%
  (Mississippi): the widest 95th percentile of the 45 pairs. The cause is item
  suppression in the congressional-district file's A01000; Montana's is 32.5%
  below HT2's at the state level. Other pairs have worse single states (the
  qualified-dividends amount pair: Hawaii, −58%).

**The two families split the control differently.** The congressional-district
file has no rows for other areas (territories, APO/FPO and foreign
addresses), so its US row equals the sum of its 51 states, and its rebased
states and districts each sum to the control itself. HT2's US row includes
other areas, so its rebased states sum to 99.2% of the control for returns
and 98.0% for amounts. In aggregate, then, the congressional-district
capital-gains targets sit above the matching HT2 shares, by 0.8% for returns
and 2.1% for amounts; state by state they scatter around that (Montana's
amount is 0.73x HT2's, below it, because of the suppression above). This is accepted, not corrected. The model has
households in the 50 states and DC only, and the national Table 1.4 row on
the same surface already asks them for the whole control; the other-area
part of HT2's split is a share no model household can carry. The
alternative, scaling the district file by HT2's 51-state share of its own US
row, would mix the two families' totals in one factor.

**Vintage.** A share divided a row by the US row of the same package, so the
package's period stamp cancelled. The value landed at the control's period
(2023) and aged from there, whether 22incd.csv was stamped ty2023, as on the
feed of that time, or truthfully at 2022. Since microcosm#1760 a district
row holds a share of its HT2 state row, so it must be of the state row's
data year: the compile refuses a package stamped at another year, and a
district row ages from the state row's period by the state row's factor
(`test_congressional_district_capital_gains_take_their_state_rows_period`).
Since the re-pin to Chronicle 13294b93 each package stamps its own tax
year, so no restamp reaches the district rows.

microcosm#1030 corrects restamped facts to age from their data year, but it
refuses any restamped fact that was rebased, so as written it refuses every
compile that carries these rows. It must admit a share whose
`soi_share_total_source_record_id` is a restamp of the same package and
stamp: move `source_period` and `uprating_from_period` to the data year,
and leave `uprating_to_period` at the control's period. Starting the aging at
2022 instead would apply the Table 1.4 2022-to-2023 fall twice (x0.761).
Whichever of the two changes merges second runs its CI on a merge ref that
contains the first; the stamp test above then fails until that narrowing is
in place.

### Effect on the pinned feed

Release compile at 2024 on the `51aa40f` feed, as above. "Before" is #1036 on
main; "after" adds microcosm#1038's changes, including the column exclusions
below (#1224), which remove 1,464 of the 1,466 specs:

| `full` surface | Before | After |
|---|---:|---:|
| Congressional-district capital-gains returns, states and districts (each sum) | 29,845,710 | 12,392,020 |
| Congressional-district capital-gains amounts, states and districts (each sum) | $1,522.19B | $1,270.86B |
| California returns / amount | 3,808,930 / $214.08B | 1,581,478 / $178.73B |
| New York returns / amount | 2,015,540 / $127.96B | 836,858 / $106.83B |
| Compiled targets, all on `full` | 33,250 (`f09571684885`) | 31,784 (`6e1ac91262bc`) |
| `national_state` targets | 6,102 (`882f4764a248`) | 6,102 (`84504a7afd57`) |

On the `41b2fb2` feed, merged with microcosm#1030, the compile keeps 31,748
targets (`4cc4cfb7a147`) and `national_state` 6,102 (`4dfe25b1238a`).
[us-chronicle-feed-repin.md](us-chronicle-feed-repin.md) ("Follow-up
(microcosm#1038)") explains the 36 more rows that leave `full`.

- The 974 congressional-district capital-gains rows move by one factor per
  measure: 0.415202720927 for returns and 0.834893818418 for amounts.
- The two US rows retire.
- The Historic Table 2 rows keep their values. The 120 of them (102 on
  `national_state`) gain only `soi_share_total_source_record_id`, which is
  the whole `national_state` change.

### Two mislabeled columns in the same package

On the same surface, Chronicle's `congressional_district_2022` package reads
four IRS columns under measure ids whose concept they do not carry. Of the
package's 56 measures, 50 have a twin in a Historic Table 2 package, and
these four are the only ones that read a different column from their twin:

| Measure id | Congressional-district column | Doc-guide definition | Column the measure means |
|---|---|---|---|
| `limited_state_local_taxes_returns` / `_amount` | N18425 / A18425 | State and local income taxes (Schedule A line 5a) | N18460 / A18460, limited state and local taxes (line 5e) |
| `premium_tax_credit_returns` / `_amount` | N85530 / A85530 | Additional Medicare tax (Form 8959 line 24) | N85770 / A85770, total premium tax credit |

The SALT amount rows summed to 1.98x their national target on `full`. The
premium-tax-credit amount was already dropped by a hard-coded check, but the
returns rows compiled as `assigned_aca_ptc` recipients.

`US_FISCAL_TARGET_SOURCE_COLUMN_EXCLUSIONS` in `fiscal_targets.py` now drops
all four, keyed by (measure id, `layout.source_column_id`). It lists them in
the release's exclusion receipt. A corrected package that reads the right
columns passes untouched. A congressional-district fact of a listed measure
that names no column refuses the compile, so a feed schema change cannot
quietly lift the exclusion.

Of the six measures with no HT2 twin, `interest_paid_deduction_*` reads
N19300 / A19300, mortgage interest paid (Schedule A line 8a), while
`interest_deduction` is the line 10 total (lines 8a-8c and investment
interest on line 9; A19300 is 85.6% of it in the TY2022 US row). That is a
component of the concept, as N01000 is a superset of capital gains, not a
different concept, so it is left out of the register. Whether those rows
should ship as shares of a national line 10 control or be dropped is a
separate decision. It also governs the `state_cd` surface, which bridges
them onto the HT2 basis.

`test_pinned_feed_no_congressional_district_family_sums_past_its_national_target`
holds the invariant for every congressional-district family on `full`.

