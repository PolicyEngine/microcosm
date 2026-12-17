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
policyengine-uk's 95 firm inputs (at `b40cca0f4`) microcosm sets. The build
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

Tier 2 step 2 (opt-in, `--vat-mix` with `--vat-mix-dir`,
`uk_runtime/firm_vat_mix.py`, status "assumed") scores the solve's VAT on
each SIC section's standard, reduced, zero-rated and exempt sales shares and
effective input VAT rate from the Supply and Use Tables, read through the
VAT Act treatment table (pinned by sha256). It reads no ABS figure: trade is
rebuilt on the SUT alone, on step 1's gross-sales basis, with goods bought
for resale passed through at their sales rate. It **fails alone**: on thinned
builds the pre-registered stop conditions on the VAT band fit, held-out VAT
by sector, step 1's ratios and the weight spread fired. At the SUT-derived
rates the frame's net VAT without a re-solve is about 0.6 of HMRC's band
totals; that is consistent with the frame carrying about half of real
turnover, the hypothesis the coverage fix (DBT BPE, now step 3) re-tests the
mix against. The export's supply
columns are unchanged.

Tier 2 step 3 (opt-in, `--bpe-section-tail` with `--bpe-coverage-dir`,
`uk_runtime/firm_bpe_coverage.py`, status "assumed") replaces the paper's
log-uniform £5m-£50m draw of the open turnover band with a truncated Pareto
on [£5m, £50bn] for each eligible SIC section block. The shape is solved so
that the block's base-weighted turnover equals DBT BPE 2025 Table 5
registered turnover (all businesses less unregistered no-employee ones). It
is a draw only, after thinning, with no new solve target; with step 1 on,
its centring is rerun, shifting each section's ratios by a constant. A block
is pinned if its turnover is published, non-private bodies hold at most 10%
of its £5m+ enterprises, and the solved shape lies in [0.3, 3]. Ten blocks
are pinned; K (unpublished), P, Q, R, S (over the 10% non-private limit) and
A (default already above target) keep the default draw. In the
pre-registered 2 x 2 with the step 2 VAT mix it **fails with the mix**.
Turnover retention through the solve missed for I, M and N (and J on one
seed). The held-out VAT-by-sector score fell, although the 19-section
absolute error fell by about 30%, most of that from the tail. The weight
spread rose above 3, as it did with the mix alone. The tail alone is not a
working configuration either: the solve leaves pinned blocks at 44-77% of
target turnover and step 1's ratios drift. Both stay opt-in and off, the mix
stays as report columns, and step 4 starts from step 1 alone.

Tier 2 step 3b (opt-in, `--vat-bands-exclude-o` and
`--bpe-block-turnover-targets`, `uk_runtime/firm_vat_target_spec.py`, status
"assumed") changes targets only: it takes section O's refunds out of the
calibrated net-VAT bands (all in the top band, since HMRC publishes no
sector x band table) and adds each pinned block's BPE turnover as a solve
target. It **fails**: the bands fit within 0.1% and the blocks within 0.3%,
but the solve loaded block A, the held-out VAT-by-sector score fell, a
count score fell slightly more than allowed and the weight spread stayed
above 3. So the targets are hittable, and the failure
is consistent with the liability rule's rate structure (post hoc reading).
The bands need net VAT of 7.4% of registered turnover at the bottom,
falling to 3.5% at the top; both rules fall with size but less steeply (the
mix 5.9% to 4.0%, the paper formula 9.2% to 6.9%), and the section rates miss
HMRC's (C, G and L too low; F, H, I, J, M and N too high). The flags stay
opt-in and off; step 4 starts from step 1 alone.

Tier 2 step 3c (opt-in, `--turnover-first`, `uk_runtime/firm_turnover_first.py`,
status "assumed") makes BPE block turnover the solve's value anchor and keeps
the six net-VAT band rows as checks at loss weight 0, so the weights do not
depend on the VAT rule (identical under the paper formula and the mix). It
**fails** on one condition: two count scores fell slightly more than allowed
(ONS population 0.00082 and employment 0.00058, against 0.0005). Blocks fit
within 0.32%, the sections with no block target stayed within their bounds,
the weight spread stayed below 3, and step 1's input ratios fit closer than
under the paper targets. VAT is a check: the mix is 1.11-1.13 times HMRC's
band total with O out and the paper formula 1.83-1.85 times. The flag stays
opt-in and off; ABS runs as report columns on step 1 alone.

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

Tier 2 step 5, headcount coverage (opt-in, `--headcount-coverage` with
`--bpe-dir`, `uk_runtime/firm_headcount_coverage.py`, status "assumed", role
"draw"), runs the BPE small-band redraw and the mid and large headcount
remaps after the solve and compares in-frame private (ONS legal statuses 1-4)
employees with DBT BPE 2025 Table 1. It fails. On step 1 alone with the
paper targets (thinned builds, seeds 42-44), every weight, score and
turnover is unchanged and every row keeps its ONS band. The 1000+ and
500-999 bands match BPE by construction (0.998-1.009), and the bands below
250 sit at 0.99-1.10 of BPE. But 250-499 is 1.24-1.27 times BPE, against a
pre-registered limit of 1.10. The solved weights hold 9,345-9,486 private
in-frame firms at 250+ (ONS 8,365; BPE 8,335), and the remap puts the excess
in 250-499. Paybill is 1.01-1.02 times ASHE in A and 1.12-1.14 in H. Headcount is
assigned by headcount rank, while turnover is the paper's, capped at £50m and
drawn independently, so no per-firm ratio of pay or headcount to turnover is
meaningful with the flag on. The BPE bands were seen before the build, so
this is not a held-out test. The flag stays opt-in and off and is not used
downstream: the PAYE RTI check runs on step 1 alone, with the 1000+ gap open.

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
copies of policyengine-uk 32c8e0a37's formulas for 2024, computed in its
stored dtypes, beside official totals copied from held fixtures. On a
committed fixture of 282 synthetic firms evaluated by policyengine-uk, the
copies equal it bit for bit. On thinned builds their totals, components and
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

Firm counts by ONS industry group. Tier 2 step T2b
(`uk_runtime/firm_industry_group_counts.py`, a check on kept builds) adds no
build, flag or receipt record. Its tool reads T2's thinned reference builds
and compares in-frame weighted firm counts by ONS industry group with ONS UK
Business 2025 Table 12, which is no solve target. It also gives the
registered share by group beside HMRC's trader counts by sector. The step
runs: the builds' weights equal cell A, and no existing source file changes.
On seeds 42-44:

- Retail (group 47) is 2.02 times ONS and health (86-88) is 0.15 times. The
  distance between the two group shares is 0.12.
- The base frame equals ONS in every group to within 0.1%, and the company
  share within a group is within 0.035 of ONS, so the gap arises in the
  solve's weights, not in the frame or the legal-status draw.
- The solve meets HMRC's sector rows, summed to each group, to within 0.5%.
  Its registration propensity is set by turnover band, the same in every
  sector, so it meets them by moving each group's total weight; the
  registered share is 0.68-0.78 in every group (its one other route is the
  out-of-frame rows).

The gate for T9b (firm weights moved so groups match ONS while traders by
sector are held) is shut. The arithmetic leaves retail as a named residual
and scales unregistered firms elsewhere, by up to 22.9 times in health. This
gives a p99 weight ratio of 3.17-3.22, against limits of 2.66-2.70, and the
maximum ratio also fails on seeds 43 and 44. T9b is not run, and payers by
section become a named residual at T11.

VAT mix level check. Tier 2 step T9 (`uk_runtime/firm_vat_mix_level.py`, a
check on held results) adds no build, flag or receipt record. Its tool writes
HMRC's net VAT liability over all eight turnover bands, with section O taken
out (£188.8bn), as the mix's liability on step 3c's saved cell Tm (the mix on
BPE-anchored turnover) plus named terms plus an unexplained residual. Its
status is "runs under fallback F3; P6 fails": a pre-registered check (P6)
failed because its own exclusion rule left no band to check, so gross output
and input tax come from fixtures under the pre-registered fallback. On seeds
42-44:

- The mix is 1.14-1.16 times HMRC.
- The terms at their central values are import VAT on goods (+£46bn, a range
  of £23-70bn between two methods), the services reverse charge (+£17bn),
  input VAT on capital spending (-£51bn, the widest range) and the VAT gap
  (-£9bn, a bracket). That leaves £30-33bn unexplained, against a limit of
  £9.4bn, and the interval is about £129bn wide. The 8 December bar is not
  met, so VAT as a check stays opt-in.
- Moving retail and wholesale toward ABS turnover shares moves mix VAT by
  £2.0bn, under the £4.7bn limit, so the tilt does not drive the level.
- The mix's taxable share by industry group ranks with HMRC's count of VAT
  traders, net of out-of-frame traders, as a share of ONS's count of
  businesses (rank correlation 0.79), and the four groups furthest below ONS
  counts are all in the lower half by taxable share, a weak test since they
  were known to be exempt-heavy. This permits proposing a step that sets the
  model's VAT registration propensity by sector (T9a). T9b stays not run, gate
  shut.

VAT registration by sector. Tier 2 step T9a
(`uk_runtime/firm_registration_by_sector.py`,
`firms/registration_by_group.py`) is an opt-in flag,
`vat_registration_by_sector`; the default build is unchanged. Before the solve
it sets each frame firm's VAT registration propensity by HMRC turnover band
and SIC division, raked on base weights so that each division's registered
traders equal HMRC's count for it. Divisions whose HMRC traders, net of
out-of-frame traders, exceed their frame firms (retail and seven small ones)
are set to 1, and the bands carry the traders they cannot hold. Six divisions
with HMRC traders but no frame row (475 traders) cannot be set. After the
solve the registered flag is drawn by band and division. The other draws made
after the solve always use the final weights, so they change with them. It
adds no target. On thinned builds of seeds 42-44 it fails one line of its
pre-registered pass line: the ONS population score is 0.9963-0.9979, below the
0.9985 floor. It passes the others:

- the weight budget: p99 of final over base weight 1.93-1.97, against limits
  of 2.66-2.70 (the maximum ratio rises, to 9.9-11.5 from 9.4-10.2, inside its
  limit);
- industry-group counts: 15 of the 16 groups other than retail come within 10%
  of ONS counts, against 5 on the reference builds;
- VAT by band, corporation tax and Employment Allowance claimants stay in
  band.

Retail, the named residual, falls from 2.02 to 1.42 times ONS. Health rises
from 0.15 to 0.54-0.57 times ONS, below its pre-written range. No tax total
moves by more than about 2% against the reference builds. The flag stays
opt-in and unused. The track's baseline stays the reference builds, T9b is not
run, gate shut, and CT payers by section become a named residual at T11.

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

Public sector coverage (check). Tier 2 step T4
(`tools/report_uk_firm_public_sector_coverage.py`) reads the legal-status-counts
builds and changes nothing in them; it is not a target. Every pre-registered
condition holds on seeds 42-44, so T4 runs. With central and local government
employment pinned to ONS, the public headcount sits 0.73-0.78 in education
(section P), against 0.16-0.18 in public administration (section O) and 0.02 in
health (section Q). In section P, public rows alone are 1.37-1.46 times RTI
employees, and all frame rows 1.54-1.63 times. Section O's employer NIC fall at
T3 (34-42%) is the rescale's: persistent public rows shrank by the ratio of the
new to the old scale factor, to three decimals, and carry 0.94-0.97 of the fall.
On a rule written before the run, T3 moved both O and P further from RTI pay.
The check proposes a step on public headcount by industry (T4a), which would
need ONS Public sector employment Table 2 (not held) or a rule on held sources
only; adding it, and any download, are separate decisions.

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
its cash total, the Employment Allowance falls 2.4% (£0.14bn), and employer NIC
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

Headcount matched to turnover (opt-in; post hoc). Tier 2 step T10p
(`headcount_turnover_pairing`) re-deals headcount among in-frame private rows
(statuses 1-4) after the weight solve, within each SIC division and legal
status, so that headcount rises with turnover, with some noise (strength 0.955).
Two uniforms keyed on the firm's id break ties and add the noise, so a row's
draw does not depend on the sample. The number of firms in each ONS and BPE size
band moves by about one row's weight in tests on made-up data; total staff is
not held. Weights, turnover and VAT do not move. Everything the build works out
from headcount later uses the new headcount. The second flag
(`profit_net_of_rd_credit`) lowers the profit of each company with R&D by 20% of
its R&D, and not below zero. HMRC states Corporation Tax liabilities before
company tax credits, and the profit step inverts that total, but the rules count
the credit as taxable income, so without the flag it is counted on top. Compare
corporation tax with HMRC before the credit, with or without the flag. Both were
designed after trial figures were seen. The matching does not fix firms with
1,000 or more staff, because the frame's turnover stops at £50m. T10p fails
on thinned builds: on seeds 43 and 44 its count line (L3) misses by 2.74 and 2.37
row weights in health and social care, against a limit of 2, because the rule
carries count misses from education, whose rows stand for many more firms. Every
other line passes. The share of private firms with a paybill above their turnover
falls from 29% to 12%, and is still 77% at 1,000 or more staff. Later steps start
from T5-ph and use neither flag.

Tier 2 step T10p-2 (microcosm#2091, post hoc, one attempt) keeps T10p's rule but
sets the count miss to zero for each legal status whenever its next division is
in a different ONS Table 12 industry group. A group's band counts then move by at
most one row's weight unless a cut is forced by an empty band or by cuts that
cannot cross. In that case the 2-row-weight line can still fail, and made-up
examples do fail. A stop fires if the running miss passes its proved bound. The
build uses the new rule; T10p's rule stays reachable through a function argument
for tests. Pre-registration: `tier2-T10p2-preregistration.md`. T10p-2 fails at
stage 0, before any build: its national size-band line (L2) misses on seeds 43
and 44 (0.99796 and 0.99509 against 0.9980), because group misses no longer
cancel. L3 passes with room (at most 0.60 row weights). Later steps start from
T5-ph and use neither flag.

T10p-3 (tier 2, opt-in, post hoc, Fable's last allowed design on this route)
keeps T10p-2's per-group miss and bound. Among the cuts that stay inside that
bound, it takes the one that brings the national band count miss nearer zero.
Pre-registration: `tier2-T10p3-preregistration.md`. T10p-3 passes, labelled
post hoc (third design, written after T10p failed L3 and T10p-2 failed L2). On
three thinned builds every line holds: national size bands (L2) 0.9991 to
0.9994, the worst industry-group cell (L3) at most 1.01 row weights, and the
policyengine-uk check matches. Private firms with paybill above turnover fall
from 29% to 12%, and at 250-999 staff from about 97% to 11-15%. It does not fix
the 1,000+ firms: about 78% still have paybill above turnover, because turnover
stops at the £50m top band. Its costs: London's share of private staff rises
from 18-20% to 22-23%, other regions swing by seed, the 1,000+ rows halve,
company profits fall by £7.7-8.3bn and the R&D credit roughly doubles. It stays
opt-in, and later steps start from T5-ph.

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
