# US household type and filing status targets

The default US fiscal compile binds eight national ACS 2024 household cells
and sixteen IRS SOI tax-year 2023 filing-status cells (microcosm#880). The
next certified build consumes them from scratch. These targets address the
excess of married couples with children and the shortage of people living
alone; a change in fit still needs a calibration receipt.

## Sources and bound cells

Chronicle supplies ACS 2024 1-year tables B11001 and B11003 from
`packages/census/acs1_{b11001,b11003}_{national,state}_2024`, with period
`calendar_year: 2024`. The record sets are
`census_acs.acs1_2024.{b11001,b11003}.{national,state}`. Only national estimates
bind. All targets sum household indicators and use family `census_households`,
role `household_type` and materializer `household_type`.

| ACS cell | Indicator | National estimate |
| --- | --- | ---: |
| B11001 001 | Households | 132,737,146 |
| B11001 003 | Married-couple family | 61,980,084 |
| B11001 005 | Other family, male householder, no spouse present | 6,913,098 |
| B11001 006 | Other family, female householder, no spouse present | 16,073,357 |
| B11001 008 | Householder living alone | 38,315,363 |
| B11003 003 | Married-couple family with own children under 18 | 22,978,636 |
| B11003 010 | Male householder, no spouse present, with own children under 18 | 2,960,087 |
| B11003 016 | Female householder, no spouse present, with own children under 18 | 7,732,969 |

The compiler reviews and excludes state estimates because this change adds
national constraints only; Puerto Rico lies outside the US national universe.
Margins of error measure uncertainty rather than levels. The remaining
national estimates either follow from the bound partition or split own
children by age, which remains deferred. B11001 009, nonfamily households not
living alone, follows as 9,455,244 when the five B11001 constraints fit exactly.

Chronicle's `packages/irs_soi/table_1_3` supplies four record sets,
`irs_soi.ty2023.table_1_3.filing_status_{returns,agi,ctc_returns,ctc_amount}`,
with period `tax_year: 2023`. Each binds single, married filing jointly
(including surviving spouses), married filing separately and head of household
for return count, adjusted gross income, nonrefundable child and other
dependent credit return count, and that credit's amount. Existing SOI dollar
aging carries amounts to the build year; counts retain the published values.
These use the existing SOI compiler and tax-unit materializer.

The Table 1.3 all-status returns and AGI cells repeat the national totals of
Tables 1.1 and 1.2, which give one value; the Table 1.1 targets bind and the
copies do not ([US target nesting](us-target-nesting.md)), so only Table 1.1
supplies them. Table 1.2 in the pinned feed has no CTC count
or amount: Table 1.3's two CTC totals instead remain implied by the four bound
filing-status cells. Published rounding can leave a one-unit difference.

The [feed re-pin procedure](us-chronicle-feed-repin.md) records the source
commit, digest, row delta and reconstruction command. The generated parity
manifest gives each new row either a compiled entry or a reviewed exclusion
with its reason. The 2023 ACS reviewed exclusion remains separate from these
2024 household families.

## Existing constraints and overlap

On the pinned feed (Chronicle `00151520` with the eight record sets), the
national compile binds 27,414 targets and the `national_state` surface 6,427;
main binds 27,392 and 6,405. The 24 additions replace two superseded national
CTC aggregates, a net increase of 22. All other target names and values stay
unchanged. No existing target counts all households, household
types or a specific filing status.

The table records the overlap review of 12 November 2026, on the feed pinned
that day, where `national_state` went from 6,102 targets to 6,124. Some of its
Historic Table 2 rows have since moved to tax year 2023
([feed re-pin](us-chronicle-feed-repin.md)).

| Existing record sets | Cells and geography | Source period | Relation to new cells |
| --- | --- | --- | --- |
| `usda_snap.national_average_monthly_households`; `usda_snap.state_average_monthly_households.{maro,mpro,mwro,nero,sero,swro,wro}` | `average_monthly_households`, national and 51 states/DC | FY2024 | SNAP participants only, rather than all households |
| `hhs_acf_liheap.fy2024.national_profile` | `households_served`, `state_programs`, national | FY2024 | Assisted households only |
| `irs_soi.ty2022.historic_table_2.us` and `.state_broad.<postal>` | All-status return counts, national and 51 states/DC | TY2022 | All tax units rather than specific statuses |
| `irs_soi.ty2023.historic_table_2.state_agi.<postal>` | All-status return counts, four high-AGI bands per state/DC, rebased to state controls | TY2023 | Income distribution, rather than filing-status distribution |
| `irs_soi.ty2023.state_2022.us.return_count` and `.eitc_three_or_more_children_returns` | National all returns and EITC returns with three or more qualifying children | TY2022 data (`22in54us.xlsx`), labelled tax year 2023 in the feed | All-status total or receipt subset |
| `irs_soi.ty2023.table_1_1`, `.table_1_2.all_returns`, `.table_4_3.all_returns_excluding_dependents` | National all-status return counts, including the Table 4.3 dependent exclusion | TY2023 | No status split; Table 1.1 supplies the duplicated all-status returns and AGI |
| `irs_soi.ty2022.historic_table_2.us` | National all-status CTC claims and amount | TY2022 | Superseded by the newer Table 1.3 status partition; both old aggregates receive reviewed exclusions |
| `irs_soi.ty2022.historic_table_2.state_broad.<postal>` | All-status CTC claims and amount, 51 states/DC | TY2022 | The same credit vectors split by state; they stay bound beside the status partition (see below) |

The new eight ACS cells add household composition constraints; the sixteen
SOI cells split the existing family's universe by status. The two Table 1.3
all-status duplicates stay out of the registry. The old national HT2 CTC
count and amount measure the same nonrefundable
credit vectors as the sums of the new status cells. On the pinned feed both
are tax year 2023, and the two tables still give different totals (38,503,650
claims in Historic Table 2, 38,949,527 in Table 1.3), so retaining both would
create conflicting constraints. The status partition replaces these two
aggregates. This corrects the design's missing overlap and explains why the
net count increase is 22 rather than 24.
The profile gate now requires all four national Table 1.3 CTC amount cells and
all four claim cells.
The existing CTC critical-fit selectors cover each new status count and
amount, keeping their default 15% tolerance and the older names for
historical releases. The incumbent-improvement rule lets a row past 15% pass
only if three things hold: the incumbent diagnostics passed to the release
carry the same row with the same target, the new fit improves on the
incumbent's, and the new error is within the 25% hard stop. Diagnostics
written by a release before this change have no status rows, so against them
each status must fit within 15%. An incumbent rescored on this target surface
does carry them, and then the exception applies.

The state Historic Table 2 CTC count and amount cells
(`irs_soi.ty2023.historic_table_2.state_broad.<postal>.all.ctc_claims` and
`.ctc_amount`) split the same vectors by state, and they stay bound. On the
pinned feed the states sum to 0.986 of the four statuses' claims and 0.989 of
their amount; `test_us_fiscal_targets.py` checks that neither sum exceeds its
four statuses' total. The ACS-local lane selects the same state cells as
targets, so retiring or rebasing them here would change that lane's targets.
This change keeps them and leaves that choice to the re-pin that moves both
Chronicle pins together. The state refundable CTC cells share a vintage with
the national refundable cells, so they don't conflict. Other pre-existing SOI
vintage choices stay outside this change.

## Materializer and household universe

`us_runtime/household_type_targets.py` reads the person's `person_household_id`,
`A_EXPRRP`, `A_MARITL`, `age` and `is_female` columns and aligns to the household
table's `household_id`. It raises for missing columns, missing parent
households, invalid codes or anything other than one householder per housing
household. It uses observed inputs without a microsimulation.

CPS relationship codes 1 and 2 identify the householder. A family household
has a code-1 householder and at least one relative on its roster (codes 3 to 5
and 7 to 10). The roster check matters for ACS records only: the ACS loader
gives code 1 to a householder whose only other member is a foster child, whom
Census counts as a nonrelative. In the Census ASEC person files for income
years 2022 to 2024, all 113,697 households with a code-1 householder have a
relative, so the check changes no household that carries Census's own codes.
Codes 3 and 4 identify a spouse present. A family with a spouse is
married-couple; other families split by the householder's sex. One member
identifies living alone. An own child has relationship code 5, age
under 18 and marital-status code 7 (never married). The module also provides
nonfamily and child-presence complements for checking partitions. A state
filter, when supplied, reads household `state_fips`.

ACS's native household `TYPEHUGQ` distinguishes housing units (1) from
institutional and noninstitutional group quarters (2 and 3). The ACS loader
retains a one-person household-table placeholder for each group-quarters
resident, recodes their relationship to 14 and replaces zero household weight
with person weight. The indicators exclude both kinds before checking for a
householder. An ACS provenance row missing its type refuses.

ASEC's raw household table carries `HRHTYPE`. Its source producer
(`CensusCPS.generate` in the archived US data package, commit `40314a75`)
reads the complete `hhpub` table and retains every household referenced by a
person, including group quarters. `asec_pool._remap_source_year` now maps
`HRHTYPE` onto the pooled persons by their source household id, and
`build_pooled_asec_unit_frame` moves it onto the constructed household table.
The indicators exclude codes 9 and 10 before checking householders; ASEC group
quarters can have multiple people and a valid householder. Codes 1–8 identify
housing households. See the [Census 2024 ASEC dictionary and Appendix D](https://www2.census.gov/programs-surveys/cps/techdocs/cpsmar24.pdf).
Carrying this field leaves the CPS SPM universe unchanged: its sample includes
these noninstitutional group-quarters residents, unlike the ACS SPM sample.

A frame that carries `HRHTYPE` leaves no household to the roster alone. A
missing code refuses on any household on the ASEC arm, and on any household
without `TYPEHUGQ`. The arm comes from the first tag present,
`household_spine` before `household_support_channel`, as the SPM universe
producer reads it. ACS households carry `TYPEHUGQ` and need no `HRHTYPE`, so stacked
ACS rows pass. A household that carries both codes refuses. The pooled ASEC
frame cannot trip these checks. `_remap_source_year` refuses a missing code in
each source year whose household table carries the field.
`build_pooled_asec_unit_frame` refuses a household whose persons disagree or
all lack the code, so a pool in which only some years carry the field refuses
too. Each PUF support clone copies its native household row with the code.

Today's certified frame was built before this carry and lacks `HRHTYPE`.
The re-solve receipt can still run on it: when that field is absent, ASEC
records use the existing roster classification. **The receipt therefore
counts all 59 native group-quarters records in the pinned 2024 ASEC survey as
housing households, and the 48 one-person records as living alone.** All 59
have positive source weights and exactly one code-1/2 householder; the
householder check cannot remove them. Those are source-record counts, not a
weighted population correction or a statement about cloned row counts. A
re-solve cannot recover this missing distinction. A fresh source build carries
the field and excludes their weighted contributions from household cells while
retaining their persons and positive weights. The 2024 survey archive is
income year 2023 (`asecpub24csv.zip`), not the income-2024 processed H5.

The release records this limit rather than leaving it to the documentation.
When any household carries neither `TYPEHUGQ` nor `HRHTYPE`, the materializer
emits `HouseholdUniverseFallbackWarning` (a `UserWarning`). The release tool
also prints a warning with the number of those households and their initial
weight: the target frame's household weights before the solve, not the solved
release weights. Its calibration diagnostics carry a
household-universe receipt at `build.target_compilation.household_universe`,
and its build manifest carries the same receipt at
`gates.target_compilation.household_universe`. The release computes it on the
target frame it calibrates, whether materialized fresh or reloaded from its
checkpoint. The receipt counts households (unweighted rows) and their initial
weight classified by `TYPEHUGQ`, by `HRHTYPE` and by the roster fallback. For
each compiled household-type target, it gives the initially weighted value and
the part that fallback households supply. On today's frame every ASEC household
falls back, so those parts bound the fallback's reach rather than isolating
the 59 group-quarters records. A run without household-type targets records no
receipt. The scorers and the release's post-export audit materialize their own
frames: they emit the materializer's warning but record no receipt, so a
scorer's household slices still compile alike.

For every valid roster, each result is zero or one. Married-couple family,
other family with a male householder, other family with a female householder
and nonfamily partition households. For each family type, with and without
own children partition its total. State masks partition each national
indicator. Tests compare all eight bound indicators with a second plain
pandas implementation on Hypothesis-generated rosters, including group
quarters and shuffled rows, and require zero or two householders to raise.

## Household total and solver mass

Route A calls `tools/build_us_fiscal_refresh_release.py`. Previously that tool
rescaled base household weights to the Census person-population benchmark in
`_with_base_population_mass_repair`, then passed `mass="conserve"` to all
three solve arms: dense `calibrate`, sparse `calibrate_l0_refit` and
`calibrate_exact_k_ladder` (which passes it through selection and refit).
Their conserved total came from the materialized frame's household weights,
not from a household-count fact. The validated multispine arm preserves its
input importance weights instead of applying that person rescale.

A doc-linked Route A release's recorded mass repair starts at
134,690,323.34024483 households and multiplies by 1.0253031783870294 to reach
138,098,416.6187297, with 334,200,000 people. This differs from the 122.54M
starting total studied in microcosm#1212. Under that Route A conserved total,
the four bound type cells would imply 14,816,514.6187297 households in
B11001 009, rather than ACS's 9,455,244.

This change sets the shared `US_FISCAL_CALIBRATION_MASS` to `FREE_MASS` and
passes it at all three solve calls. B11001 001 binds the housing-unit total.
The initial person-population rescale and national-scale gate still check the
starting frame; their recorded `calibration_mass_policy` now says `free`.
The solver's usual weight caps, fit requirements and release gates still
apply. Changing three calls and binding the total is the smaller change that
also handles group quarters correctly: a single conserved total over all
household-table rows cannot imply a housing-unit count while group-quarters
placeholders carry positive weights. No new conserved total enters the solve.
`us/spec/calibration.yaml` still says `mass: conserve`, the only value its
schema allows. The release takes its mass policy from the release tool, not
from that file; updating the contract and its schema is a separate change.

Route A restores the publisher's `A_EXPRRP` from all three pinned Census
ASEC person archives before relationship recoding (`asec_pool._prepare_year_input`).
The source loader checks complete person-id joins and conflicting carried
values. The loader has a fallback for a source without `A_EXPRRP`, and its
codes cannot support these targets: a member with neither a spouse nor a
parent in the household gets code 12, so a householder living only with a
sibling or a parent counts as nonfamily. Both base builders restore Census's
codes for every year, so they never use the fallback. A full base built
without that step also lacks the at-interview coverage recodes it restores,
so a release stops at the reported-coverage vintage gate before the solve. A
sample build only records that gate's failure and goes on, so don't read its
household-type fit if the gate failed.

The doc-linked staging checkpoint expands to 19,435,668,409 dataset bytes,
above this change's optional cross-check limit of about 8 GB. No full-frame
cross-check, calibration or release ran for this change.

## SOI universe and remaining work

The existing SOI materializer in `_base_simulation_household_columns` filters
by AGI, taxable-only status, filing status, EITC receipt and child count,
itemization and geography. It applies no `tax_unit_is_filer` mask. A national
all-AGI return count therefore counts every tax unit. The [existing state
AGI-band documentation](us-fact-to-target.md#state-agi-bands-bind-as-shares-of-the-state-total-microcosm940)
explicitly describes this behavior, including nonfilers.

Table 1.3 uses that same universe. Adding a filer mask to its statuses alone,
while keeping Table 1.2's all-unit total, would force nonfilers' weight to
zero if the totals fit exactly. Whether the entire SOI family should instead
count filed returns needs a separate change and receipt. The new constraints
do not establish that all tax units are filed returns.

The compatibility-recertification drift scorer applies the same filing-status
partition to nonrefundable CTC amounts and positive-CTC claims. Its metric
definitions retain `ctc_amount` and `ctc_claims` for all eight status rows, so a
diagnostic with no retired all-status CTC row remains recertifiable. Unsupported
or contradictory status metadata remains unscored, and any unscored exact
critical row refuses recertification even when its siblings are scored.
Existing all-status metric definitions retain their serialized shape and hashes.

B11007 (households with people 65 and over) and B12002 (marital status by age
and sex) remain follow-ups from microcosm#1212. The calibration receipt and
next certified build remain separate operator work under the
[US release build rule](us-release-build-rule.md).
