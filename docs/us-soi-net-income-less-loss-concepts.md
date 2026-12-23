# SOI business, partnership and rental "net income (less loss)" concepts

Historic Table 2 (HT2) and the congressional-district file publish business,
partnership/S-corp and rental/royalty income as one signed column each. Until
microcosm#1228 the target compiler bound those columns to one-sided model
concepts. This page records what each IRS column counts, what the model
measures, and how `fiscal_targets.py` binds them now.

## What each column counts

| Measure ids | Column (HT2, district file) | Definition (2022 and 2023 doc guides) | Form line |
|---|---|---|---|
| `schedule_c_income_{returns,amount}` | N/A00900 | "business or professional net income (less loss)" | Schedule 1 line 3 |
| `partnership_scorp_income_{returns,amount}` | N/A26270 | "partnership/S-corp net income (less loss)" | Schedule E line 32 |
| `rental_royalty_income_{returns,amount}` | N/A25870 | "total rental and royalty net income (less loss)" | Schedule E line 26 |

The amount nets losses against income. The count is every return with an
entry on the line, net income or net loss. Table 1.4 splits each line into a
"net income" column and a "net loss" column, and the HT2 columns are their
union. Publication 1304 prints this convention for its own "(less loss)"
lines: in the TY2021 report's summary table, TY2020 business "net income
(less loss)" returns are 27,727 thousand = 19,977 net income + 7,750 net
loss, and partnership and S corporation returns are 9,002 = 5,902 + 3,100.

**Business income.** Table 1.4 "Business or profession" net income and net
loss:

| Tax year | HT2 N00900 / T1.4 (NI + NL returns) | HT2 A00900 / T1.4 (NI − NL) | T1.4 NI returns / HT2 N00900 | T1.4 NI amount / HT2 A00900 |
|---|---:|---:|---:|---:|
| 2020 | 1.0059 | 1.0225 | 0.716 | 1.266 |
| 2021 | 1.0064 | 1.0195 | 0.732 | 1.233 |
| 2022 | 0.9999 | 1.0272 | 0.724 | 1.289 |
| 2023 | 1.0070 | 1.0334 | 0.698 | 1.362 |

**Partnership and S corporation income.** TY2020 is the last year Table 1.4
published combined partnership-and-S-corp columns. That year HT2 N26270
(9,011,930) equals the combined NI + NL returns (9,001,513) within 0.12%,
and only 65.5% of them are net-income returns. In TY2021–TY2023 Table 1.4
splits partnership from S corporation, so no combined net-income count
exists. HT2 A26270 equals the net within 0.8% in TY2020 and the summed
partnership and S-corp nets within 0.2–0.35% in TY2021–TY2023.

**Rental and royalty income.** N25870/A25870 first appear in TY2022. Both
doc guides tie them to Schedule E line 26 alone. Publication 1304 defines
Table 1.4's "Total rental and royalty net income or loss" as "line 26 +
lines 39 and 40, Schedule E", so the Table 1.4 total also carries REMIC
income (line 39) and Form 4835 farm rental (line 40). The amounts agree:
in TY2022 HT2 A25870 is 0.919 of the Table 1.4 total net, and 0.983 once
farm rental is removed; in TY2023 the ratios are 0.919 and 0.992. HT2
N25870 is 0.97 and 0.96 of the Table 1.4 NI + NL returns. The gap is
consistent with returns whose only entries are on lines 39 or 40, or with
the population-versus-sample difference between the files; it is not
resolved here.

The workbooks are the feed-pinned `20in14ar.xls` … `23in14ar.xls` and
`20in55cmcsv.csv` … `23in55cmcsv.csv`. The script and its output are in
`~/PolicyEngine/_reviews/soi-net-income-less-loss-20261012/`
(`scripts/identities.py`, `out/identities.out`).

## What the model measured before #1228

`tools/build_us_fiscal_refresh_release.py` `_signed_component` /
`_soi_component_row` sum each SOI concept per tax unit:

- `business_net_profits`, mapped to `self_employment_income`, took the
  **positive part** and counted units with a **positive** total.
- `partnership_and_s_corp_income`, mapped to
  `tax_unit_partnership_s_corp_income`, did the same.
- `rent_and_royalty_net_income`, mapped to `rental_income +
  farm_rent_income`, kept the sign but counted a **positive** total.

Two further gaps sat on the same rows:

- **SSTB businesses.** The frame moves a specified-service business's whole
  Schedule C amount from `self_employment_income_before_lsr` to
  `sstb_self_employment_income_before_lsr` (`us_runtime/qbi_inputs.py`).
  Schedule 1 line 3 is every Schedule C, which is PE-US
  `total_self_employment_income`. The business target never saw SSTB income.
- **Farm rental.** The rental concept added Form 4835 farm rental, which
  line 26 leaves out.

## How the targets bind now

`SOI_NET_INCOME_LESS_LOSS_VARIABLES` registers three signed concepts:

| Concept | PE-US column (tax-unit total) | Amount | Count | `soi_source_concept` |
|---|---|---|---|---|
| `business_net_income_less_loss` | `total_self_employment_income` | signed sum | total ≠ 0 | `form_1040_schedule_1_line_3_net_income_less_loss` |
| `partnership_and_s_corp_net_income_less_loss` | `tax_unit_partnership_s_corp_income` | signed sum | total ≠ 0 | `schedule_e_line_32_net_income_less_loss` |
| `rent_and_royalty_net_income_less_loss` | `rental_income` | signed sum | total ≠ 0 | `schedule_e_line_26_net_income_less_loss` |

These are the frame's closest columns, with two caveats from the donor
lineage:

- **Partnership and S corporation income is narrower than line 32 in this
  frame.** The processed PUF donor builds `partnership_s_corp_income` from
  the nonpassive fields only. The retired US data package's
  `datasets/puf/puf.py` computes `(E26190 − E26180) + (E25980 − E25960)`, commented "active"
  S-corp and partnership income, and microcosm's fallback in
  `us_runtime/puf_support.py` reads the same fields. It does not use E26270,
  the line-32 total that includes passive income. The Route A frame starts
  at $315B net ($411B positive part) against a $1,158B target, so this
  binding asks calibration to roughly triple the carriers' mass; the release
  binding asked the same of the positive part. The column is still the right
  one to bind: PE-US documents `passive_partnership_s_corp_income` as a
  subset of `partnership_s_corp_income`, so the model column is meant to be
  line 32. The donor gap is a frame defect.
- **Rental's donor is `E25850 − E25860`** (Schedule E rent and royalty net
  income less net loss). Line 26 is after the passive-loss limitation; that
  these PUF fields are too is not verified here. The re-solve lands the
  line-26 net at $98.4B against $95.9B, so the levels are compatible.
  In the national base, a nonzero sum of the head's and spouse's CPS
  `RNT_VAL` identifies survey tax units with rent. Within income groups,
  reported amounts rank those units for assignment from the tax-file
  distribution of line 26, including losses. The build matches weighted
  dollars per carrier separately for gains and losses. Dependents keep
  their own survey reports on both halves. The raw `RNT_VAL` stays on the
  frame for uses such as matching reported investment income to the ACS.
  A tax-file copy's line 26 amount isn't drawn from its `RNT_VAL`, so on that
  half the match pairs one household's report with another return's amount.
  SNAP, SSI and TANF still read the shared `rental_income` input and so
  see the taxable amounts for filers on both halves.

- The six measure ids bind these concepts.
- Only HT2 and the district file are reviewed to publish them
  (`_SOI_NET_INCOME_LESS_LOSS_FAMILIES`). The same id from any other family
  raises `UnregisteredSoiNetIncomeLessLossFamilyError`, because Table 1.4
  publishes these lines as one-sided columns.
- The one-sided concepts (`business_net_profits` / `business_net_losses`,
  `partnership_and_s_corp_income` / `_losses`, `rent_and_royalty_net_income` /
  `_losses`) are reserved for Table 1.4's split columns. No pinned fact uses
  them. Two of them changed so a future leg binds correctly:
  - the business legs now read `total_self_employment_income`;
  - `rent_and_royalty_net_income` is now a positive part, like every other
    income leg. It keeps farm rental, as Table 1.4's total does.

  PolicyEngine/chronicle#346 asks Chronicle for those legs.

On the pinned feed (`consumer_facts_us_51aa40f`, compile at 2024 with aging,
the packaged district crosswalk and Medicaid substitution) the change:

- rebinds 3,294 specs. 312 are the Historic Table 2 rows on
  `national_state` (6 ids × 51 states + the US row). The other 2,982 sit on
  `full` only: 2,928 district-file rows (each id's US, 51 state and 436
  district rows) and 54 Historic Table 2 rows of the nine single-district
  states, which `full` classes as district rows;
- changes no target value, and no spec enters or leaves either surface;
- moves `national_state` `e1f9906bf0e0` → `38c1db8880da` and `full`
  `f5bd921d6b21` → `9f6c65fe8734`.

## Invariants

- **Leg conservation.** For every signed tax-unit vector and nonnegative
  weights:
  - a less-loss count equals the net-income leg's count plus the net-loss
    leg's count;
  - a less-loss amount equals the net-income leg's amount minus the net-loss
    leg's amount.

  For business this is the published identity in every year (N00900 =
  Table 1.4 NI + NL returns, A00900 = NI − NL), and for partnership and S
  corporation in TY2020's combined columns. Table 1.4's rental legs report a
  different line (Schedule E lines 26 + 39 + 40, which is why the model's
  rental legs add farm rent), and its TY2021+ partnership and S-corp legs are
  per entity type. For those two the property checks the model's own
  decomposition of one signed column, not a published identity. Hypothesis
  property: `test_net_income_less_loss_rows_are_the_sum_of_their_table_1_4_legs`.
- **End to end.** `test_net_income_less_loss_rows_materialize_signed_totals_and_nonzero_counts`
  materializes the six concepts through the SOI slice on a fake engine: a
  unit whose members net to a loss, an SSTB-only unit and a farm-rent-only
  unit, hand-computed.
- **Bounds and sign symmetry.** The less-loss count is at least the
  net-income count, and the amount at most the net-income amount. Negating
  every value keeps the count and negates the amount. Same property.
- **Family-only binding.** For any id, tax year and record-set shape, a fact
  binds its line's signed concept exactly when its family is HT2 or the
  district file, and refuses otherwise. Property
  `test_net_income_less_loss_binding_depends_only_on_the_family`.
- **Pinned feed.** `test_pinned_feed_net_income_less_loss_rows_bind_signed_concepts`
  checks:
  - every business, partnership and rental row binds its line's concept;
  - only those rows bind a signed concept;
  - no row binds a one-sided leg;
  - `national_state` carries 312 of them;
  - each family's 51 state rows sum to at most the US row. This is a data
    pin, not a law: the US row includes territories and other areas, which
    could be net negative for a signed amount.

## The method choice

These rows are on `national_state`, the surface the certified Route A
release calibrates, so changing what they bind is a ruling. Three options
were measured on the release's own calibration checkpoint (see "Effect on
the Route A calibration" below), with a fourth arm that keeps option 1 but
drops the Schedule C counts:

1. **Concept-exact (this PR).** Bind each column to the signed tax-unit
   total of its line. This needs no new facts and no share assumption.
2. **Rebase onto a one-sided Table 1.4 control**, as #1036 does for capital
   gains: HT2 state rows as shares of a national net-income leg. This needs
   PolicyEngine/chronicle#346. There is no combined partnership/S-corp
   net-income column after TY2020, and state shares of a net amount stand in
   for state shares of profits.
3. **Drop** the rows whose concept differs. That is all but the rental
   amount: 260 on `national_state`.

**The frame limits option 1.** The `puf_tax_detail` stage lists
`self_employment_income_before_lsr` under `nonnegative_outputs`
(`us/spec/sources.yaml`), although the donor's `self_employment_income` is
the signed E00900. As a result:

- the Route A frame carries 0.39M weighted Schedule C loss units before
  calibration (0.65M after), against 8.39M loss returns in Table 1.4
  TY2022;
- a nonzero Schedule C count can still be met only by adding profit
  carriers until the frame carries losses;
- partnership and rental (line 26) do carry losses: 1.68M and 3.66M units before
  calibration.

## Effect on the Route A calibration

`experiments/1228-net-income-less-loss/` re-solves the certified Route A release's `national_state` calibration from its own checkpoint (5,694 targets, 352,932 households, the release's solver settings), once per binding. Only the 312 rows differ between arms. The replay of the release's own binding reproduces it: loss 0.028420 against the recorded 0.028426, weight correlation 0.9999.

| 2024 national total | IRS (Table 1.4 TY2022 aged ×1.12; HT2 for nets and counts) | Release binding | Concept-exact (this PR) | Rebase onto Table 1.4 net income | Drop the 260 rows |
|---|---:|---:|---:|---:|---:|
| Schedule C net, incl. SSTB | $460B (HT2 $472B) | $821B | $507B | $613B | $1,321B |
| Schedule C profits | $609B | $837B | $532B | $628B | $1,333B |
| Schedule C profit units | 21.97M | 30.64M | 28.08M | 21.89M | 19.03M |
| Schedule C units with an entry | 30.35M | 31.29M | 29.37M | 22.49M | 19.55M |
| Partnership/S-corp net | $1,158B | $1,021B | $1,120B | $1,119B | $811B |
| Partnership/S-corp profit units | ≤ 7.34M | 9.48M | 7.26M | 7.27M | 5.13M |
| Rental and royalty net (line 26) | $95.9B | $248.6B | $98.4B | $118.2B | $95.1B |
| Rental and royalty units with an entry (line 26) | 9.40M | 14.09M | 9.32M | 10.67M | 14.25M |
| The 5,382 other targets within 10% | | 93.96% | 93.96% | 94.13% | 94.43% |
| Kish ESS | | 77,794 | 77,306 | 81,036 | 84,834 |

- The concept-exact binding is right on what the IRS columns measure, and costs nothing elsewhere.
- Its Schedule C profit units (1.28×) and profits (0.87×) are off because the frame has few Schedule C losses.
- The rebase gets profits right and the net 1.3× high, for the same reason. It also needs PolicyEngine/chronicle#346 and has no partnership counterpart.
- Dropping the rows lets Schedule C reach $1.3T.

The experiment's README has the arm definitions, the checks, per-measure state fit and the full totals.
