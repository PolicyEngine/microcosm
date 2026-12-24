# UK Firm Support Plan

Microcosm should support firms as a first-class population while keeping the
same boundary that now applies to person and household calibration:

- Ledger is the only source of calibration target values and target contracts.
- policyengine-uk is the executable policy/rules surface for firm taxes: VAT,
  and later corporation tax, employer NICs, the apprenticeship levy and
  business rates, through its `Firm` entity (PolicyEngine/policyengine-uk#2939).
  Axiom's UK VAT RuleSpec stays available as an optional cross-check, not as
  the rules home.
- Microcosm owns frame construction, model features, target activation, solver
  inputs, diagnostics, and published population artifacts.

The firm microsim paper remains a reference implementation and validation
baseline. It should not become the long-term source of target values, policy
logic, or release artifacts.

## Status

Tracking issue: microcosm#1705. The first step brings
`uk_runtime/firm_generation.py` up to the paper (sector-conditional employment,
two-universe calibration with per-band registration propensity, stratified
thinning with base weights, `in_frame` and `vat_scope` flags), moves it onto the
public solver (microcosm#636) and fixes the input-ratio imputation
(microcosm#258). It adds the rules seam (`uk_runtime/firm_rules.py`: a
`UKFirmRules` protocol whose outputs are keyed by `firm_id`) and a firm table
export with policyengine-uk's firm column names (`uk_runtime/firm_table.py`).
The existing Axiom VAT evaluator is wrapped behind the seam.
`uk_runtime/firm_policyengine_uk_rules.py` adds `PolicyEngineUKFirmRules`, which
runs policyengine-uk's firm entity on the candidate table and reads
`firm_vat_liability_if_registered`. It is tested engine-free with a fake
simulation; the released policyengine-uk has no firm entity yet, so its only
real-engine check is local, against PolicyEngine/policyengine-uk#2940.
`tools/build_uk_firms.py` (`uk_runtime/firm_build.py`) runs a local UK firm
build: generation, attributes and export to `uk_firms.parquet` with a JSON receipt of
inputs, configuration, rule period, data years, accuracy and rules provenance.
It has no publish or staging path. The country-neutral pieces (band draws,
thinning, the two-universe calibration, the rules seam, the engine-input
checks and the receipts comparison) live in `microcosm.build.firms`. A parity test on the
paper's committed 2024-25 tables (`test_uk_firm_paper_parity.py`) checks the
generator against golden numbers from paper runs, and
`tools/uk_firm_paper_parity.py` prints the full comparison locally.

Region and legal status are drawn after calibration from ONS UK Business 2025
Tables 8, 12 and 13 (`uk_runtime/firm_attributes.py`; legal status is
conditioned on the turnover band through Table 13 and on the employment band
through Table 12), with Table 15 held out, and feed policyengine-uk's
`firm_region`, `firm_in_england`, `firm_legal_form`, `firm_is_public_body`
and `firm_is_charity`. Public corporations (ONS status 4) export as
`COMPANY` and as public bodies, so they are liable to corporation tax and
outside the Employment Allowance; every non-profit body or mutual (status 7)
is assumed a charity. ONS does not name limited liability partnerships; they
most likely sit with companies (status 1), so they are charged corporation
tax although an LLP is transparent for tax. That is a caveat, not a drawn
flag. `firm_table.UK_FIRM_POLICYENGINE_UK_INPUT_STATUS` records which of
policyengine-uk's 165 firm inputs (at `14babd3d8`, the draft firm stack's
head; 95 at `b40cca0f4` before step N0) microcosm sets. The build
receipt's `data_years` records the year each input group's source describes,
apart from the rule period.

An engine-free test checks the export against a committed snapshot of
policyengine-uk's firm variables. Value-free target candidates for the next
Ledger sources are declared in `uk_runtime/firm_target_candidates.py`; they are
not yet in `uk/uk_firms_targets.json` or the solve.

`firm_paybill` is an opt-in assumed input (headcount × ONS ASHE section mean
pay, `uk_runtime/firm_paybill.py`). Further opt-in assumed labour inputs,
each from a saved source, are the Employment Allowance flags, public sector
headcounts and the pay split below the secondary threshold. The labour link
(`--bpe-dir`, `uk_runtime/firm_headcount.py`) prepares the firm table for
linking to household data later; no person-firm link exists yet. It redraws
headcount inside the ONS 0-4 band by legal status from DBT Business
Population Estimates 2025 Table 3, sets `firm_employees` to employment less
assumed working proprietors, and adds `firm_sic_division`, `ons_employment`,
`firm_employee_size_band`, `firm_mean_pay` and `firm_is_public_sector`. A
labour match should agree on jobs by SIC section and public/private, by
region and by size band, on paybill by section and on the share of pay below
the secondary threshold, each side calibrated to external totals, not to the
other. The concepts differ: APS size is by workplace and the firm table's by
enterprise; FRS and RTI regions are by residence and the firm table's by
enterprise location; ONS employment counts working proprietors. The opt-in
Employment Allowance take-up draw (`--employment-allowance-takeup-dir`) uses
HMRC's 2024-25 claimants by employee size band, which then become in-sample.

Taxable profit (`--profit-dir`, HMRC Corporation Tax statistics, so CT is
in-sample) and R&D expenditure (`--rd-tax-credits-dir`, HMRC R&D tax credit
statistics) are opt-in assumed inputs. Both go to ONS status 1 companies
only, so public corporations pay no corporation tax.

Rateable value (`--rateable-value-dir`, the VOA rating-list stock) is an
opt-in assumed input. `uk_runtime/firm_empty_property.py` reads the MHCLG
empty-property figures as a standalone diagnostic; the build does not set
the empty-property inputs.

The consumption link (`--consumption-dir`, `uk_runtime/firm_consumption.py`)
splits turnover into household, intermediate and other final sales by SIC
division from the ONS Supply and Use Tables 2024, with a division × COICOP
share table from the household consumption bridge for matching to LCFS
spending levelled to Consumer Trends. Household spending is at purchasers'
prices, so trade margins sit with retail and wholesale. Firm household sales
therefore cannot equal Consumer Trends: split in proportion to supply (an
assumption, `uk_household_purchases_supply_decomposition`), 2024 household
purchases outside imputed rent are about £903bn of domestic output at basic
prices, £233bn of imports, £163bn of distributors' margins and £99bn of taxes
less subsidies (plus £21bn bought from the motor trade directly). Imports and
taxes are outside UK firms' output at basic prices, so outside the
share-allocated household sales (gross trade turnover still includes resold
imports, and turnover includes excise duties). Firm-side household sales also
fall short because the generator's turnover is capped at £50m (unless the
opt-in `--bpe-turnover` tail is used) and is drawn independently of
employment, and because much of real estate, finance, insurance and health
output is imputed, non-market or unincorporated. Trade turnover is gross,
while SUT trade output is the margin only. The SUT year (2024) is not BPE's
(2025).

Tier 2 step 1 (opt-in, `--sut-industry-dir` with `--sut-input-ratio`,
`uk_runtime/firm_sut_ratio.py`, status "assumed") re-centres the paper's
input-ratio draw per SIC section on the ONS Supply and Use Tables 2024
(`tests/fixtures/uk/firm_sut_industry_2024`). SUT section totals are not
solve targets: the frame's turnover covers about 57% of SUT output, from 2% of
section O to more than all of section G. Each section's turnover-weighted
input ratio is centred on intermediate consumption over output, with the
imputed rent of owner-occupiers and section T left out. Trade is rescaled to
gross sales with distributors' margins (`phi_G`, an assumption), because SUT
nets goods bought for resale out of both trade output and its intermediate
consumption; supply at purchasers' prices probably overstates trade's gross
sales, so the G target (0.878) likely sits high. This industry-basis G ratio
differs from #1786's report-only `firm_sut_input_ratio` column, which uses a
product basis with ABS gross turnover for G. K, O, P and Q keep their SUT
centres but are flagged: their
tables are whole-industry (non-market output, FISIM) while frame firms are
their market fringe. The draws are the paper's, shifted once per section on
the full frame, so the solve, which still calibrates to the same VAT and ONS
targets, moves the solved ratios off their centres by a few points.
Compensation of employees and gross operating surplus are report-only
checks.

In the checks below, cell A is step 1 on the paper's targets.

Tier 2 step 4 (opt-in, `--abs-check-dir`, `uk_runtime/firm_abs_check.py`,
status "assumed", role "check") records the solved frame against the ONS
Annual Business Survey 2024 (read before the build, used only after the
solve). It changes no weight, target or column. On step 1 alone with the paper targets (thinned builds, seeds
42-44), the frame covers 0.53 of ABS turnover over the 14 comparable
sections (B-J, L, M, N, R, S; A, P and Q are ABS "part" rows and K and O
have none). Its input ratios sit 0.048-0.051 from ABS purchases over
turnover (ABS-weighted mean absolute gap), against 0.135-0.142 without step
1 (already seen at design stage). The SUT targets alone sit 0.032 from
ABS; the largest section gaps are S, R, J and N. Within trade,
every division's input ratio sits at 0.88-0.89, as predicted: one shift and
one `phi_G` cover all of G. Retail is 0.10 above ABS's 0.791. The frame
holds 0.68 of ABS retail turnover and 0.25 of wholesale. Retail is half of
the frame's trade turnover, against 0.29 in ABS; that was outside its
pre-written range. ABS was seen at design stage: this is a check, not a
held-out test of step 1, and no ABS figure changes step 1.

PAYE RTI check (national). Tier 2 step 6a (opt-in, `--paye-rti-check` with
`--paybill-anchor-dir`, `uk_runtime/firm_paye_rti_check.py`, status
"assumed", role "check") reports paybill and headcount against the national
PAYE RTI and D.11 anchors after the solve, in four groups, and in-frame firm
counts by ONS employment band and legal status group against ONS Table 12.
It runs: on step 1 alone with the paper targets (thinned builds, seeds
42-44), every weight and score equals cell A. The frame's headcount is
0.832-0.835 of RTI payrolled employees, and its paybill is 0.854-0.860 of
RTI pay and 0.874-0.880 of D.11
(0.775-0.777, 0.793-0.798 and 0.812-0.817 on in-frame rows only). These net
offsetting gaps (jobs and proprietors against persons, a public sector at
0.08-0.10 of ONS's, out-of-frame rows in, private 1000+ firms short of
BPE), so none is a coverage rate. In the count table, private firms are 1.015
of Table 12 in total, rising with size from 1.01 (0-4) to 1.12-1.13 (250+),
while statuses 5-6 are 0.45-0.49 and status 7 0.61: the solve pins each band
over all statuses and legal status is drawn after it, so the private excess
and the public and non-profit shortfall are the same firms. The 1000+
headcount gap stays open. This is not a held-out test: the national figures
were computable from saved results before the step.

PAYE RTI check (by SIC section). Tier 2 step 6b (opt-in, `--rti-section-dir`
with `--paye-rti-check`, `uk_runtime/firm_rti_section_check.py`, status
"assumed", role "check") adds `by_section` to the PAYE RTI record: frame
headcount and paybill by SIC section against RTI payrolled employees and pay
for 2024-25, read from the November 2026 reference table (`pay_basis`
"published"). It runs: every weight, score and 6a figure equals cell A, and
the firm table is identical with and without it. In public administration,
education and health (O, P, Q) frame headcount and paybill are 0.21-0.22 of
the RTI figures; RTI pay there exceeds frame paybill by £252-256bn, against a
national pay gap of £166.6-173.8bn. In finance (K) frame paybill is 0.24-0.29
of RTI pay, a further £73-78bn. In the other sections together frame paybill
is 1.21-1.22 of RTI pay, £158-166bn more than RTI. The ratios are not coverage
rates: the frame counts jobs and working proprietors by enterprise section,
RTI counts payrolled persons by the section of the PAYE scheme, and public
bodies can sit in different sections on each side. This is not a held-out
test: ASHE already showed the section pattern.

Firm tax totals record and rule doubles. Tier 2 step T2 (opt-in,
`--tax-totals-dir`, `uk_runtime/firm_tax_doubles.py` and
`uk_runtime/firm_tax_totals.py`, status "assumed", role "check") adds
`uk_firm_tax_totals` to the receipt. It holds the seven firm taxes under numpy
copies of policyengine-uk's formulas for 2024 (32c8e0a37 at step T2,
14babd3d8 since step N0), computed in its stored dtypes, beside official
totals copied from held fixtures. On a committed fixture of synthetic firms
evaluated by policyengine-uk (282 at T2, 302 since N0), the copies equal it
bit for bit. On thinned builds their totals, components and
section figures equal the policyengine-uk check to 1.2e-8, so later tax
steps can read the record without running policyengine-uk. No total is a
target. The step runs: weights equal cell A exactly, and the firm table is
identical with and without the record. On seeds 42-44:

- VAT is 1.03-1.05 of HMRC's all-band net liabilities, and 1.00-1.02 over
  the six bands from the registration threshold up, which the solve targets.
- Below the threshold, the frame's voluntary registrants pay £3.1bn, where
  HMRC's band is a net repayment of £0.3bn.
- Employer NIC is 0.88-0.89 of cash including Class 1A (the basis until
  T8 pins Class 1A).
- The apprenticeship levy is 0.56-0.58 of cash.
- Employment Allowance cost is 1.79-1.80 of HMRC's, with claimants at 0.99.
- Corporation tax is 0.99 of liabilities.
- Business rates in England are 1.17 of net collectable.
- No firm carries the bank flag, so the bank surcharge is 0 against £0.97bn.

This is not a held-out test: the policyengine-uk results on a seed 42
thinned build and the full build showed these ratios.

Legal status by size. Tier 2 step T3 (`uk_runtime/firm_legal_status_counts.py`)
is an opt-in flag, `legal_status_counts`; the default build is unchanged. The
paper's legal-status draw is blind to the solved weights. With the flag, after
that draw and the small-band headcount redraw, each ONS UK Business 2025 Table
12 cell (industry group by employment band) has its weighted status counts
brought to Table 12's status shares of the cell's in-frame weight, by
relabelling the fewest rows in a seeded order. Out-of-frame rows and the
weights are unchanged, and it adds no target. Columns that read status change
with it: the status flags, public-sector headcounts (rescaled), the mid-band
headcount remap, paybill, the Employment Allowance flags, profit, R&D and
rateable value. On thinned builds of seeds 42-44 it relabels 4,357-4,551 rows
(25,800-30,300 weighted firms) and passes its pre-registered pass line. The
policyengine-uk check holds: the rule doubles match policyengine-uk to within
1.2e-8, and only the 19 pre-registered columns change. On those builds:

- private firms with 250 or more employees fall by 296-351, from 1.12-1.13 to
  1.08-1.09 times Table 12's 8,365;
- corporation tax (0.987-0.992 of liabilities) and Employment Allowance
  claimants (0.993-0.994 of HMRC's) stay in band.

The weights, VAT and total rateable value do not move; corporation tax and
claimants move by under 0.05%. Public-sector employment is pinned to ONS, so
the headcount of rows relabelled into central or local government leaves the
total. Weighted employment falls 1.7-2.0% and employer NICs 2.0-2.6%, so
employer NICs move further below HMRC cash (0.86-0.87, from 0.88-0.89). The
levy and paybill also move further below their official totals, and net rates
further above. The rest of the 250+ excess, 7.4-9.2% above Table 12, comes
from the solved weights' mix of industry groups, which this step does not
change. So the large-firm headcount remap (T6) is not ready. The flag stays
opt-in, as every step using Table 12 must until Table 12 is registered in
Chronicle.

Public headcount by industry (opt-in). Tier 2 step T4a
(`public_headcount_by_industry_dir`) places the pinned 5.997m of central and
local government headcount by industry class, using ONS Public sector employment
Table 2 (March 2025, a fixture rather than a Chronicle source): O 1.665m, P
1.658m, Q 2.265m, and other 0.409m as the residual. It adds no rows and changes
no weight or status, and the flag-off build is unchanged. On thinned builds of
seeds 42-44, every pre-registered condition holds and the rule doubles match
policyengine-uk. The two pass lines depend on Table 2 alone and were known before
any build. Public rows are now 0.52 times RTI employees in education (all frame
rows 0.68-0.69), 0.51 times in health (0.57-0.58) and 1.05 times in public
administration. Employer NIC rises £0.59-0.78bn and the paybill £4.5-5.9bn,
within public bodies only. NIC, the levy and the paybill move toward their
official totals by under 1% and stay out of band. The paybill guard is
0.767-0.774, which projects T6's guard to 1.236-1.239 against its 1.25 limit.
Public corporations are assumed to sit outside O, P and Q, which nothing held can
test; the bound on that error is their 154k. The model's own section mix places
"other". Public health's 2.2m sits on 24-33 status 5 rows, with single rows up to
239k, because there is no cap, so only totals are set: per-employer figures in
public health (size bands, 250+ counts, levy payers) are not a credible employer
structure. All figures are in-sample.

Pay by employer size (opt-in; post hoc). Tier 2 step T5 (`pay_by_size_dir`) sets
pay level by employer size from ONS ASHE ad hoc 004960 (mean weekly pay by
employer size band, 2003-2015, a fixture rather than a Chronicle source). Each
non-public row with employees takes its band's 2011-2015 mean ratio to the
all-employee mean, rescaled within its industry section so that each section's
paybill is unchanged; central and local government rows are untouched. The
pre-registered step did not run (stop S3): its stability check stopped it,
because the 50-99 band's ratio varies by 0.041 across the five years against a
0.04 limit. A post hoc variant (T5-ph, opt-in `pay_by_size_post_hoc`), designed
after that stop and before any value was read, knowing only which band had
failed, reports the band as window-unstable and adds a stricter condition: the
pass lines must also hold under each single year's ratios. T5-ph passes (post
hoc): on thinned builds of seeds 42-44, every condition holds and the rule
doubles match policyengine-uk. The levy rises about 11% (£0.25bn), to 0.61 of
its cash total, the Employment Allowance falls 2.4-2.5% (£0.14bn), and employer NIC
after the allowance rises by the same amount; total paybill and employer NIC
before the allowance are unchanged to within 3.3e-9 relative (float32 storage),
and every other tax total is unchanged. In the 50-249 employer band the
Employment Allowance goes to no claimants: the few hundred firms that claimed
sat just under its £100,000 NIC limit (as the take-up draw's proxy measures it),
and their pay rise takes them over it. Measured against the frame's own mean,
every size band but 1000+ sits above ASHE's ratio, because the frame has far
more small-firm employment than ASHE's 2015 jobs shares. The ratios are
2011-2015 and mix public pay into the 250+ bands; holding section paybill
double-counts the gradient that industry mix already carries; public
corporations take a private gradient. All figures are post hoc and in-sample.

Tier 2 steps that did not pass. Each was pre-registered, and its code is not
on this branch. Each closed pull request keeps its step's code and results.

| Step | Pull request | What failed |
| --- | --- | --- |
| 2, VAT mix from the Supply and Use Tables | PolicyEngine/microcosm#1916 | Band accuracy, VAT by sector, the input-cost fit and the weight limit |
| 3, BPE turnover coverage | PolicyEngine/microcosm#1917 | With the VAT mix on: turnover kept after the solve, VAT by sector and the weight limit |
| 3b, VAT target specification | PolicyEngine/microcosm#1919 | Section A turnover, VAT by sector, the weight limit and, marginally, the ONS population score |
| 3c, turnover first | PolicyEngine/microcosm#1956 | The count scores only |
| 5, headcount coverage | PolicyEngine/microcosm#1958 | Firms with 250-499 employees: 1.24-1.27 of BPE, against a 10% limit |
| T9, VAT mix level check | PolicyEngine/microcosm#1974 | Check P6 is recorded as failed, though it could not be evaluated: its exclusion rule left no band. The step ran under its fallback (F3) and did not meet its bar |
| T9a, VAT registration by sector | PolicyEngine/microcosm#1980 | The ONS population score: 0.9963-0.9979, against 0.9985 |
| T5b, pay spread in micro employers | PolicyEngine/microcosm#2000 | Employment Allowance cost and its claimant count, on every seed |
| T6, private headcount of 250 or more | PolicyEngine/microcosm#2005 | The paybill guard: paybill is 1.2505, 1.263 and 1.227 times ASHE on seeds 42, 43 and 44, against a limit of 1.25 |
| T10p, headcount matched to turnover | none; local branch `uk-firm-headcount-turnover-pairing`, not on GitHub | Firm counts by legal status, size band and industry group on seeds 43 and 44: 2.74 and 2.37 row weights, against 2 |

T10p was pre-registered, but its design came after trial figures were seen, so
it is also labelled post hoc.

Light sample (opt-in). `uk_runtime/firm_light_sample.py` (`light_sample_rows`
and `light_sample_seed`, or `tools/draw_uk_firm_light_sample.py` on a saved
table) draws an exact number of firms after the last attribute is set, refits
their weights to the full table's own totals, and writes a separate file. The
firm table and its receipt do not change. The sample stands in for the full
table, faults included; it is not evidence that the full table is right. The
design was chosen on exploratory runs of an older full build.
It was judged by a pre-registered rule: 20 draws against the full table's own
tax totals and reforms. The rule, its tool and the result are in
PolicyEngine/microcosm#2089.

Large-firm stratum (opt-in; judged as step RB2 on seeds 42 to 44 at spread
1.193, every judged line holding; off by default).
`uk_runtime/firm_large_firm_stratum.py` (`large_firm_stratum`,
`large_firm_stratum_dir` and `large_firm_stratum_spread`) draws every ONS
Table 12 body of 250+ staff as a record at weight 1 from published cells
(BPE 2025 Tables 2, 5 and 6 at 250+, `tests/fixtures/uk/firm_bpe_large_2025`),
with fixed shuffles and no seed. The rest is drawn without ONS's 250+ column
and solved to the targets the stratum leaves. `firm_turnover` stays the VAT
base, at most £50m; the rest of a body's turnover is the Microcosm-only
`firm_turnover_outside_vat_base`. The spread has no default: the rule settles
it in its part 2 (1.193 was judged). The option is refused with every option
outside T5-ph's recipe; a shorter recipe is not refused, but only the full
recipe was judged.

With the option on, and the profit and R&D options both present, right after
the R&D draw `firm_taxable_trading_profit` becomes
`max(T - 0.2 x firm_qualifying_rd_expenditure, 0)`, where `T` is the profit
worked back from the allotted HMRC liability and 0.2 is policyengine-uk's
merged-scheme R&D expenditure credit rate. policyengine-uk adds the credit to
taxable profit, so without this the tax already in `T` would be charged again
on the credit. Profit cannot go below zero, so where a claimant's credit is
above `T` the excess stays taxed: corporation tax before credits reads about
1.006 to 1.007 of HMRC's figure rather than 1.000. The receipt records this
under `uk_firm_large_firm_stratum_rd_netting`. Its `credit_netted_gbp` is the
whole credit of all claimants, including the part the floor leaves taxed
(`credit_left_taxed_gbp`), and its rule text names the step's sealed note,
which is not in the repo. With the option on, corporation tax after credits
falls to about 0.946 of HMRC's figure (0.992 in today's base), because once
large companies' R&D is placed the model's credit doubles and is not tied to
HMRC's cost of the relief. The default build does not net the credit; it
still taxes it twice (£1.1bn to £1.3bn of tax on the credit, by seed), so
corporation tax before credits reads 1.012 to 1.014 of HMRC's figure. That is a
known fault left for its own opt-in step. With the same rule and floor, that
step would reach about 1.005 to 1.007 on paper, not 1.000; the rest needs the
R&D draw to take account of profit.

R&D credit netting (opt-in; step RDX; off by default). `rd_credit_netting=True`
on `build_uk_firm_dataset` applies the stratum's rule to the base without the
stratum: right after the R&D draw, `firm_taxable_trading_profit` becomes
`max(T - 0.2 x firm_qualifying_rd_expenditure, 0)` on every row. It needs
`profit_dir` and `rd_tax_credits_dir` and is refused with `large_firm_stratum`,
which already nets the credit. It is not refused with other options, but only
T5-ph's recipe was judged. The receipt gains `uk_firm_rd_credit_netting` (the
same fields as the stratum's record, with its own rule text naming the step's
sealed note, which is not in the repo) and `config.rd_credit_netting`. It is a
half fix: on T5-ph's recipe, corporation tax before credits goes from 1.012 to
1.014 of HMRC's figure to 1.005 to 1.007, and 37% to 51% of the credit stays
taxed under the floor. The headline corporation tax total barely moves, because
most of the tax removed was already cancelled by the credit; the credit paid out
above firms' tax rises by about as much. The rest needs the R&D draw to take
account of profit. Tables built with the option on are a different base from
T5-ph, so byte checks against T5-ph do not apply to them.

Headcount-to-turnover matching on the large-firm stratum (opt-in; step RBP;
off by default; built on seeds 42, 43 and 44). `headcount_turnover_pairing=True` on
`build_uk_firm_dataset` runs T10p-3's rule (`firm_headcount_turnover_pairing.py`,
copied unchanged; strength 0.955) on the rows outside the large-firm stratum,
right after the stratum's public staff hold and before employees and pay. It
gives the existing headcounts of in-frame private firms to firms in the order of
their turnover, with noise, inside each SIC division and legal status. Stratum
bodies, weights, turnover, VAT columns, regions and statuses do not change; pay,
the Employment Allowance, rateable value and the R&D draw read the new headcounts.
It needs `large_firm_stratum`, `bpe_dir`, `bpe_mid_headcount` and
`legal_status_counts`; the stratum's own check refuses `bpe_turnover` and
`bpe_large_headcount`. T10p-3's profit repair is not carried, because the stratum
already nets the R&D credit. The receipt gains `uk_firm_headcount_turnover_pairing`
(the module's record, with T10p-3's 1,000+ label replaced by one about bodies of
250 or more staff, and three labels of its own) and
`config.headcount_turnover_pairing`. Built on seeds 42 to 44, every sealed line
holds: with the option off, seed 42 builds the same bytes as the stratum base;
turnover per head over BPE at 10 to 249 staff reads 0.82 to 1.19; and every
stratum, VAT, weight, tax and Employment Allowance line holds as before. Private
employers paying more than their turnover go from 28% to about 11% to 12%, and
from about 77% to 11% at 10 to 249 staff. Some things get worse or do not
improve. One-employee firms get worse, 10% to 18%: no firm's turnover changes,
but the firms left at 0 to 1 staff are the ones with less turnover. Bodies of 250
or more stay at about a third, and finance at about a half. Staff move between
regions: among all private staff, Wales falls 8% to 10% and the South West 5% to
8%, while London and the North East gain 3% to 5%; among the firms the rule
touches, outside the stratum, the changes are about twice as large (Wales 14% to
15% down). The lines were set after the paper case was seen, and the strength
has no independent evidence.

The VAT formula that the steps' saved builds use was written in steps 2 and 3.
Those lines are kept, word for word, in
`uk_runtime/firm_vat_liability_formula.py`.

The other policyengine-uk firm inputs (capital expenditure, the other
pay-distribution inputs and several flags) wait for sources.

## External Prerequisites

The first integration should depend on these upstream artifacts:

- Ledger source packages:
  - `ons-uk-business-firm-targets-2025`
  - `hmrc-vat-firm-targets-2024-25`
- Ledger target profile:
  - `uk_firms`
- policyengine-uk firm variables (rules home), once the `Firm` entity merges:
  - `firm_vat_liability_if_registered`, `firm_vat`, `firm_vat_registered`
  - later: corporation tax, employer NICs, apprenticeship levy, business rates
- Axiom UK RuleSpec (optional cross-check only):
  - `uk:policies/govuk/vat#firm_must_register_for_vat`
  - `uk:policies/govuk/vat#firm_vat_registered`
  - `uk:policies/govuk/vat#firm_treated_as_vat_registered`
  - `uk:policies/govuk/vat#standard_rate_output_vat`
  - `uk:policies/govuk/vat#recoverable_input_vat`
  - `uk:policies/govuk/vat#net_vat_liability`

Microcosm should reject a UK firm build if those Ledger packages/profile are not
available. A build needs one rules engine (policyengine-uk once its firm entity
is released; Axiom is accepted only as a cross-check or a stand-in until then). It should not fall back to repo-local CSV targets. `tools/build_uk_firms.py`, which
reads the paper's processed CSVs from `--processed-dir`, is a migration harness
for parity with the paper, not that build.

## Phase 1: Frame Contract

Add a `firm` entity table contract in `microcosm-frame`:

- Required identifiers: `firm_id`, `source_firm_id`, `source_firm_key`.
- Required weight column: `firm_weight`.
- Core columns: annual turnover, employment, sector code, VAT registration
  status, standard-rated taxable supplies, input VAT, and net VAT liability.
- Optional link columns for future mixed household-firm populations:
  `owner_person_id`, `owner_household_id`, and ownership share.

Initial UK firm builds can be a single-entity frame. Household/person ownership
links should be a later extension unless a downstream use case needs joint
personal and business incidence.

Acceptance gates:

- Stable row ordering by `firm_id`.
- Strict weight schema validation for `firm_weight`.
- No target-value columns embedded in the frame contract.
- Compatibility with existing `Frame` accounting helpers.

## Phase 2: Ledger Target Activation

Add a `microcosm-build` target-profile resolver for `uk_firms`:

- Read Ledger consumer facts and the `uk_firms` target profile.
- Select only facts matching the profile's source names, source measure IDs,
  record-set IDs, geography level, and groupby dimensions.
- Expand each profile row into solver targets by the selected Ledger fact
  constraints, such as turnover and employment bands.
- Preserve Ledger fact keys in diagnostics and release traces.

Microcosm may decide whether a selected Ledger fact is active, warning-only, or
unsupported, but it must not mutate the target value. Period alignment should
follow the profile's declared `latest_not_after_build_base_period` policy.

Acceptance gates:

- A build fails if an active target lacks a Ledger fact key.
- A build fails if an active target value came from outside Ledger.
- Diagnostics include source package ID, source record ID, aggregate fact key,
  period, geography, and target activation status.

## Phase 3: Rules-engine VAT Metrics

Firm metrics come through the `UKFirmRules` seam. The production adapter is
`PolicyEngineUKFirmRules` (VAT only so far, verified locally against the
unreleased policyengine-uk firm entity), which builds a
policyengine-uk simulation from the firm table (policyengine-uk column names)
and reads its firm variables. The Axiom adapter below stays as an optional
cross-check; nothing yet records the difference between the two.

For the Axiom cross-check:

- Convert firm entity rows into the Axiom input variables used by
  `uk:policies/govuk/vat`.
- Treat modeled or source-observed active VAT registration as the
  `firm_has_active_vat_registration` Axiom input and preserve a reconciliation
  diagnostic against `firm_must_register_for_vat`.
- Use `firm_vat_registered` for HMRC registered-trader target filters and
  `firm_treated_as_vat_registered` for liability calculations.
- Compute `standard_rate_output_vat`, `recoverable_input_vat`, and
  `net_vat_liability`.
- Return metric arrays keyed to `firm_id`, not positional row order alone.

The initial implementation can accept `standard_rated_taxable_supplies_value` and
`input_vat_on_business_purchases` as modeled or imputed columns. Classification
of reduced-rate, zero-rated, and exempt supplies should be an explicit future
rules/data task, not hidden in a Microcosm adapter.

Acceptance gates:

- Metric outputs are deterministic for a fixed input frame.
- `net_vat_liability` supports negative values for repayment positions.
- The rules engine and its variable or rule IDs appear in metric provenance.
- No handwritten TypeScript/Python VAT calculation is used as a substitute for
  the rules engine.

## Phase 4: UK Firm Base Builder

Add a `microcosm-build` UK firm builder that constructs an initial national firm
frame before calibration:

- Seed firms from ONS turnover and employment structures.
- Add sector and taxable-supply features from available source distributions.
- Impute inputs and input VAT with a documented stochastic model.
- Mark all modeled/imputed columns with provenance.

The first builder should be national only. Local-area or sector-rich firm
allocation can follow after the national target profile and VAT metrics are
stable.

Acceptance gates:

- The uncalibrated base can be regenerated deterministically from a seed.
- Source and imputation provenance appear in build traces.
- The builder emits no hard-coded calibration target values.

## Phase 5: Calibration and Release

Use `microcosm-calibrate` to solve firm weights against activated Ledger targets:

- ONS enterprise counts by annual-turnover band.
- ONS enterprise counts by employment band.
- HMRC VAT-registered trader counts by turnover band.
- HMRC net VAT liability by turnover band.

The first release artifact should be separate from household releases, for
example `policyengine/populace-uk-firms`, until ownership links and joint
person-household-firm calibration are implemented.

Acceptance gates:

- Solver diagnostics report absolute and relative error by Ledger fact key.
- Release trace contains the Ledger target profile ID and the rules engine
  (policyengine-uk version and variables, or Axiom rule IDs for a cross-check)
  used for VAT metrics.
- Static validation compares against the firm microsim paper's published target
  groups, but those paper CSVs are validation inputs only.
- CI covers the target resolver, rules adapters, frame schema, and a small
  synthetic firm calibration fixture.

## Open Design Questions

- Whether `firm` should remain a standalone entity or become an owned entity
  linked to persons/households in the default UK frame.
- How to reconcile source-observed VAT registration with the rules engine's
  mandatory and voluntary registration rules.
- How to represent sector mappings between SIC, HMRC trade sectors, and future
  supply classifications in policyengine-uk.
- Whether future local firm distributions should be calibrated from Ledger
  targets, allocated from national targets, or both with explicit source
  hierarchy rules.
