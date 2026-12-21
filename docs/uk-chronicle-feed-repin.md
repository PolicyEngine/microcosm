# Re-pin the UK Chronicle consumer feed

One reviewed Chronicle artifact identity, `uk/chronicle_feed.json`, governs
every UK consumer of the feed: the national references and membership, the
local census, the local references, the local validation levels and the
vendored per-concern fact resources. The target contract
(`uk/uk_population_targets.json`) is likewise one file for both grains. A
re-pin is therefore one reviewed change; the surfaces regenerate from the same
artifact and cannot drift apart silently (the local census and the validation
register restate the pin and are drift-gated against it).

Rebuild the complete UK bundle and consumer artifact in
`PolicyEngine/chronicle` at the declared commit. Keep the resulting
`consumer_facts.jsonl` and `manifest.json` together; do not commit either
file. The untracked default location is `.codex-work/consumer_facts_uk.jsonl`
+ `.codex-work/consumer_facts_uk_manifest.json` (also mirrored as the artifact
directory `.codex-work/uk-artifact/` for the calibration runner); the hermetic
regeneration tests accept a `CHRONICLE_UK_FACTS` override and skip only when
neither is present.

Verify both SHA-256 digests and the manifest's `facts_sha256`, row count, and
schema version, then update `uk/chronicle_feed.json` and the two tests that
restate it: `tests/engine_free/uk/test_uk_chronicle_feed.py` (the pin and the
consumer-fact schema digest) and `tests/engine_free/uk/test_uk_full_targets.py`
(`test_current_national_and_local_pins_share_one_reviewed_identity`). A schema
digest moves for every country whose feed is built after the Chronicle change,
so the NZ pin (`nz/chronicle_feed.json`) moves at its own next re-pin. Set the
pin's `consumer_fact_schema_versions` from the manifest, not by hand from the
last pin. A feed whose rows carry a newer per-row `schema_version` needs that
row contract declared in `microcosm.build.chronicle_epoch` first
(microcosm#1509):

- the UK pin loader, and `chronicle_feed_identity` and
  `validate_chronicle_feed_pin` where the factor and transport code use them,
  refuse a pin naming an undeclared row contract;
- the UK code that reads the feed's rows refuses rows on an undeclared row
  contract, or rows whose contracts differ from the pin's list: the full and
  national builds and the vendoring tool on the committed artifact (exactly
  the pin's list), the release certifier likewise when it is given the
  committed feed (it holds the feed to the operator's digests), and the
  reference generators, the compile-parity tool and the DESNZ constituency
  builder on a subset or on the rows they parse (each a contract the pin
  lists).

Microcosm declares `ledger.consumer_fact.v1` and `chronicle.consumer_fact.v2`
to `v5`; the v5 schema's digest is `acd33a09…`. Then
regenerate. Vendor
the per-concern fact resources (step 5) before the national generator: the
generator refuses to compile against a vendored resource whose feed identity
differs from the pin, so on a fresh pin step 5 has to run first. The rest go in
this order:

1. the national references and membership with
   `tools/generate_uk_target_references.py` (pass the stable
   `--source-fact-feed` label recorded in the membership);
2. the local census with `uv run --no-sync python tools/census_uk_local_targets.py`
   (it restates the pin from the shared declaration);
3. the local references and membership with
   `tools/generate_uk_local_target_references.py` (same label);
4. the local validation-level register's `source_feed` block
   (`uk/local_validation_levels.json`), which the loader checks against the pin;
5. the vendored fact resources with `tools/vendor_uk_ledger_facts.py`
   (`uk/ledger_fact_vendor_selections.json` names them; each records the feed
   identity it was taken from);
6. the signed compile parity receipts with
   `tools/build_uk_ledger_compile_parity_signed_differences.py`, one `--surface`
   at a time with nothing else running: the tool holds every parsed fact, and
   on abf0921 a run over both surfaces peaked at about 25.5 GB and the local
   surface alone at about 23.9 GB, past a 24 GiB machine. On a smaller machine,
   the local receipt and the local references and membership can be generated
   from a cut of the pinned artifact to the constituency and local-authority
   rows that match a local contract selector, as microcosm#1306 did. That holds
   only while every local reference sits at those two levels and reads no facts
   outside its own selector (widen the cut for any other level, such as BRMA
   rows at `statistical_scope`); check that the regenerated files move only
   where the change intends;
7. the release input coverage manifest with
   `tools/build_uk_release_input_coverage_manifest.py`: it hashes the CGT
   conditioning resource, whose vendored header records the feed identity.

Both compile parity receipts are read at build time: the release-blocking
preflight gates `uk_ledger_compile_parity_*` compare each signed value with the
live compile, so a receipt left on the old pin blocks every full or dense build
and the release-cut certifier. Regenerate them on the head that will be built.

The high-value home stock (`uk/high_value_home_stock_facts.json`, with
`uk/high_value_home_value_knots.json` and `uk/high_value_home_stock.provenance.json`)
is built from feed facts too: the Census 2021 TS054 tenure record sets, the OBR
non-owner-occupied share and the ONS HPSSA seat cells. Check that those facts
are unchanged on the new pin, and rebuild the stock with
`tools/build_uk_high_value_home_stock.py` if they are not; its provenance names
the feed it was built from. The feed-gated
`test_the_pinned_feed_carries_the_inputs_the_stock_was_built_from`
(`tests/engine_free/uk/test_uk_high_value_homes.py`) runs the check: it
fingerprints what the builder's own readers take from the pinned feed and
compares it with the fingerprint recorded there for the feed the provenance
names. A stock rebuilt on a new feed records that feed's fingerprint beside it;
the test reports it.

The conditioned atomic-area supports (microcosm#931) read feed facts too: the
Scottish support's band weights come from NRS's dwellings by council-tax band
and 2022 data zone at December 2024 (record set
`nrs.dwellings_data_zone_2025.2024`, chronicle#421). Their provenance
(`uk/uk_atomic_area_conditioned_supports.provenance.json`) names the feed they
were built from and fingerprints the counts read. The feed-gated
`test_the_pinned_feed_carries_the_band_facts_the_supports_were_built_from`
(`tests/engine_free/uk/test_uk_conditioned_area_supports.py`) reads those facts
on the new pin and compares them with the provenance. If they moved, rebuild
the supports with `tools/build_uk_conditioned_area_supports.py` and update
their digests in `sources.yaml`; if not, the supports and their provenance stay
as built.

The constituency domestic energy resource (`uk/desnz_constituency_energy_facts.json`,
microcosm#1095) is built from feed facts too: DESNZ's authority and LSOA / data
zone consumption and meter counts. Its loader refuses a resource built on
another feed than the pin, as the vendored resources' readers do, so rebuild
it on every re-pin beside step 5, before anything compiles, with
`tools/build_uk_desnz_constituency_energy_facts.py` on the new artifact and
the committed atomic supports (`tools/build_uk_atomic_area_supports.py`
rebuilds those byte for byte from its cached publisher files; pass it a
scratch `--provenance-json` so the committed provenance is left alone). The
build streams the feed and takes well under a minute.

Verify the complete compiled target diff on both surfaces, including targets
outside the intended policy area, and record the value moves in the changelog
fragment. A national reference whose metadata moves (a fact key or a
geography stamp) moves the national register version even when no value
does, so the frozen scoring register of the candidate evaluation
(uk-candidate-eval) must be re-frozen before the next national solve; record
that in the history entry.

A re-pin also moves the charter-H2 parity fixture: every stage that declares a
vendored resource as an artifact binds that resource's digest into its
`stage_contract_sha256`, and the vendored headers restate the feed identity.
Regenerate it with `tools/graph_uk_spine_fixture.py` and check that only those
contract hashes move.

Two-level (country + region) contract targets fan out over the region tier
(`UK_REGION_TIER` in `microcosm.calibrate.geography_constants`), one reference per area
(microcosm#905); their cells resolve Chronicle's region- and country-stamped
facts, so a re-pin must carry all twelve areas or the national generator
refuses. The cross-grain legs of English constituencies and authorities come
from `region_code_by_area` in `local_area_crosswalk.json`, regenerated from
the sha-pinned ladder with `tools/generate_uk_local_area_crosswalk.py`.

Both release roles of `microcosm-build-uk` refuse a feed whose facts or
manifest digest differs from the committed pin. On the national role
`--allow-unpinned-feed` is an explicit diagnostic override recorded in the run
manifest; it is not a re-pin procedure. The dense role refuses that flag: the
graph's target compilation checks the supplied hashes and the artifact against
the committed pin and has no override.

History: the `ec7169b` re-pin (#887/#900) moved census household targets onto
the same Chronicle compile path as every other bound UK local family; the
`c6f9361` re-pin (#890) added the chronicle #254/#255 and #257/#258 transport
and energy packages and unified the national and local pins into this one
declaration; the `474a0ae` re-pin (#904, chronicle #263) moved the rows to
`chronicle.consumer_fact.v2`, which carries the dimension and value labels the
schema-8 target hierarchy completes from (141,400 rows, including chronicle #260's
Universal Credit packages); the `df35af7` re-pin (#929, chronicle #264 and #267)
moved the rows to `chronicle.consumer_fact.v3`, which adds the publisher's
`geography.name` to every fact (the label the hierarchy needs for constituencies
and local authorities, microcosm#920) and brought the council taxbase packages
for England, Wales and Scotland (266,390 rows); the `ec20085` re-pin (#890 PR-S, chronicle #269/#270 via PR #271) brought the domestic energy facts the energy stage levels and prices against (DESNZ Energy Trends domestic consumption, subnational consumption and meter counts, QEP average prices paid, NEED 2024, ONS 04.5 sub-classes) and the census central-heating tables (275,698 rows).
The `c5e5bf8` re-pin (microcosm#725, chronicle #273, on top of `ec20085`) then brought the HMRC CGT
Tables 7, 8 and 9 (asset type, residential property, carried interest), 276,205 rows, with no
compiled value moving on either surface.
The `7846605` re-pin (microcosm#930, chronicle #274 via PR #275, on top of `c5e5bf8`) brought the DfT BUS01 passenger and concessionary journeys by area, the BUS05i operating-revenue and support components, the NTS0303/NTS0601 trip rates by mode and age and the DfI full-fare concession journeys (277,183 rows), with the NTS0705a selection pinned to its quintile groupby because the new packages reuse the trip-rate concepts.

The `00b4b14` re-pin (PolicyEngine/chronicle#280 lane, chronicle #280/#282 and #274/#275) moved the rows to
`chronicle.consumer_fact.v4`, which names every geography once per identifier from Chronicle's
register and keeps the publisher's own text as an optional `geography.publisher_name`, and brought
the HMRC Income Tax liabilities statistics of July 2026 (Tables 2.1 to 2.6, 2023-24 outturn and the
2024-25 to 2026-27 projections), the SPI 2023-24 Tables 3.3, 3.4, 3.5, 3.8 and 3.11 and the Table
3.7 remainder, the ESA caseload by payment type and phase, the property rental income statistics
2026, the DWP Spring 2026 benefit expenditure and caseload tables and the bus journeys revenue
components (287,024 rows). No compiled value moved on either surface: the national and local
reference files are byte-identical, the vendored resources carry the same rows, and the three
compile-parity receipts are unchanged; the NTS0705a bus-trips vendor selection is pinned to its
income-quintile dimension because the #275 facts share its concepts. The compiled register version moves (`d131ebf617e3` to `4b2dc4698207`) on display metadata alone: eleven region-tier specs carry the v4 spelling in `ledger_geography_name` and `ledger_fact_label` (Yorkshire and The Humber; the East of England label), so the frozen scoring register in uk-candidate-eval needs a re-freeze before the next national solve.
The pin then moved to `5324aa2`, Chronicle main after PR #284 (the validator fix the v4 export
needed: `build-consumer-artifact` at `00b4b14` refused every renamed-geography row). The export
re-run at the fix from the same suite bundle is byte-identical (287,024 rows, the same digests), so
only the commit and the feed label move: no value, row or receipt changes.
The `505e0e7` re-pin (microcosm#1014, PolicyEngine/chronicle#287 via #288, on top of `5324aa2`)
brought HMRC CGT statistics 2026 Table 4 (Business Asset Disposal Relief and Investors' Relief
claimants, qualifying gains and tax by band of qualifying gain, individuals, trusts and all
taxpayers, 2021-22 to 2024-25; 287,150 rows). The addition is purely additive: the national and
local reference files are byte-identical, the vendored resources carry the same rows under the new
feed identity, and the three compile-parity receipts are unchanged.
The `825406f` re-pin (microcosm#1069, PolicyEngine/chronicle#302 via #305, on top of `505e0e7`) brought
the UK pension facts: Stat-Xplore State Pension and Pension Credit caseloads and amounts from
February 2023 to March 2026 (by type, age, gender, region, partner and amount band), Northern
Ireland State Pension and Pension Credit (DfC, May 2026), the DWP Spring 2026 State Pension and
Pension Credit forecast lines, Attendance Allowance, Winter Fuel Payment recipients and statistics
for winters 2023-24 to 2025-26 and the HMRC charge, the DWP workplace pension savings trends, ONS
ASHE pension membership and contribution-rate bands, HMRC pension contribution relief (2023-24) and
salary sacrifice relief (2024-25), and the OBR salary-sacrifice costing (344,402 rows). It also
carries chronicle #246, #278, #292 and #304. No compiled value moved on either surface: the
national and local reference files are byte-identical and the vendored resources carry the same
rows under the new feed identity. The artifact carries every `505e0e7` value but is not a strict
row superset: #305 rebuilt the DWP Spring 2026 package's record sets, so 44 incapacity-benefit
forecast rows come back under new keys with the same forecast line and value, and 192 rows change
only their layout fields; no UK target binds them. The five salary-sacrifice relief targets now
match two facts each (the new 2023-24 Table 6.2 rows beside the bound 2024-25 ones) and still
resolve to the 2024-25 fact. For the same reason the 2023 production compile-parity receipt gains
five ledger-only rows (the relief targets now compile at that comparison period from the 2023-24
facts); the two 2025 incumbent receipts are unchanged.

The `1ee7dfe` re-pin (microcosm#1113, PolicyEngine/chronicle#322 via #323, on top of `825406f`)
brought ONS Consumer Trends household final consumption expenditure, annual for 2020 to 2025 and
quarterly to 2026 Q1: the national and domestic totals, the twelve domestic COICOP divisions and net
tourism (sheet 0CN), their classes (sheets 01CN to 12CN) and the tourism detail (TOURCN). It also
brought DESNZ road transport energy consumption by vehicle type and fuel for 2005 to 2024, for the
UK, Great Britain, the four countries and the English regions (352,549 rows). #323 also restates the
seven Consumer Trends series already in the feed as domestic household spending: the 217 rows keep
their concepts and values under new keys, with the territory role and the price-basis,
seasonal-adjustment, unit, sheet and concept dimensions. Every other `825406f` row is
byte-identical. The national and local reference files are byte-identical; the electricity, gas and
road-fuel targets resolve to the same values through the new keys. The vendored resources carry the
same rows under the new feed identity, the Consumer Trends resource's 42 under their new keys, and
the re-pin leaves the three compile-parity receipts unchanged.

The `942a1fa` re-pin (microcosm#1123, PolicyEngine/chronicle#313 via #314, on top of `1ee7dfe`)
brought the publisher inputs for the 2025 calibration: household estimates by nation and region
(LFS 2025 for England's regions and the GB countries, NRS 2025, Welsh Government mid-2024, LPS
dwelling stock 2021–2026), mid-2025 population estimates (the UK, country and region workbook,
every local authority and the devolved council and district tables) with ONS's revision of
mid-2024, the census residence-type tables (RM120, UV101a, CT0105), monthly Universal Credit by
area from January 2025, PIPR and Scottish rent statistics, SPREE and the Welsh and Scottish
dwelling stock by tenure, and newer editions of SLC repayments, ISC, public sector employment,
land values and the DfI receipts (927,239 rows, 2.6 times the previous feed). Three selectors had to
move with the data: the ONS mid-2025 workbook lays its rows out by geography, so the population
selectors pin ages through `dimension_values` and no longer require the age layout; the
preliminary end-2025 land rows carry `publication_status: preliminary` and are bound explicitly;
and public sector employment is the mean of its four 2025 quarters. Three vendor selections pin
the periods their stages were built on (UK and regional population 2023 and 2024, the DfI series
to FY2024-25), so the only spine inputs that move are publisher revisions: the revised mid-2024
population (UK 69,256,274 against 69,281,437, twelve regional totals) and the DfI edition's
rounding of seventeen earlier values (eleven receipts and six journeys).

The comparison with the 2023 production surface is retired (microcosm#1257, María's ruling of
2026-10-13). Two compile-parity receipts remain, both at the 2025 calibration period: the national
one against the frozen incumbent registry, and the local one. Earlier entries above that name three
receipts describe the state at their time.

The `735820c` re-pin (microcosm#1240, PolicyEngine/chronicle#343 via #349, on top of `942a1fa`)
brought the inputs for the High Value Council Tax Surcharge work: the OBR's April 2026 costing
note (63 rows: properties in scope by surcharge band and the non-owner-occupied share) and the
ONS house price statistics for small areas by 2024 constituency to the year ending March 2026
(22,940 rows), plus three raw-only registrations that carry no facts (the HM Land Registry Price
Paid yearly files, the UK HPI full file and the NSPL) and are read by
`tools/build_uk_high_value_home_stock.py` against the registered sha256 pins (950,242 rows, up
23,003). No existing package moved, so no compiled target changed; one vendor selection
(`obr_hvcts_costing_facts.json`) pins the OBR note for the benchmarks gate.

The `abf0921` re-pin (microcosm#1300, PolicyEngine/chronicle#359 for chronicle#326, #339, #356, #357
and #358, on top of `735820c`) brought Universal Credit households by area split by Stat-Xplore's
Payment Indicator, HMRC stamp tax statistics, DWP's Move to UC claim rates, HBAI with its vintages,
the DWP geography of OBR table 4.9's lines, DESNZ Northern Ireland and LSOA domestic energy,
rural-urban lookups, the BUS04 country rows, Scotland's UV404 tenure by output area and census
residence type by age (1,499,301 rows, up 549,059). The v4 schema digest moves to `d953306d…` for
the new `gas_year` period type. Three selector families moved with the data, and one interim stays:

- the UC area families bind `payment_indicator: Yes` (`dwp.uc.households_by_area` at both grains
  and the four child bands, whose summed operands name it too), because Chronicle retired the
  all-claims cells. The cells now count paid claims, as the GB caseload that controls them does, so
  the bridge's factor moves from 0.921 to about 1.001, and the bridge refuses a factor more than 2%
  from one (`max_factor_shift`) on each grain's GB total, read before any group rescales it and on
  the pass that carries the off-surface cells;
- twelve OBR table 4.9 lines are stamped Great Britain or England and Wales
  (`TARGET_ID_GEOGRAPHY_PINS`), and the `obr.state_pension` diagnostic reads its Great Britain
  fact; no value moved;
- the DESNZ vendor selections pin Great Britain (Northern Ireland's rows share its concepts). The
  local-authority one accepts `gas_year` and `calendar_year` rows; its expected row count and the
  per-fuel reads pair gas with gas years and electricity with calendar years, and every sub-national
  lookup names its period type (`energy_pricing.SUBNATIONAL_PERIOD_TYPES`, gas year Y with calendar
  year Y), so the 56 regional and 347 local-authority gas rows come back under new keys with the
  same values;
- the local energy rows keep Great Britain's share of UK households as the interim for its share of
  the Energy Trends level. The Northern Ireland facts are now in the feed, on a basis DESNZ calls
  not directly comparable, and María ruled on 2026-10-16 that the interim stands until a change
  stacked on this re-pin derives Great Britain's part from them. (microcosm#1306 retires it: Great
  Britain's part is its share of DESNZ's sub-national consumption with Northern Ireland's
  all-domestic row added, and that change regenerates the local compile-parity receipt's 694 kWh
  rows.)

Values move only for the UC area rows: each cell is its area's paid claims, where it was its
all-claims count scaled by the GB paid share, so the cells keep the GB caseload's total and each
takes its own area's paid share, as each child band takes its own. The membership reports show it:
every national reference resolves the fact it resolved before except the twelve restamped OBR
lines, and every local one except the 3,508 UC area cells and the 346 local-authority gas
consumption cells, which Chronicle restamped as gas years with the same values. The vendored
resources carry the same values, and the charter-H2 fixture moves twelve stage contract hashes. The
local compile-parity receipt is regenerated on this pin, and only the UC cells' signed values move:
3,507 of the 3,508 change, and one, which now equals the incumbent, leaves the receipt; the full
surface was not recompiled for this entry. The twelve restamped OBR lines move the
national register version with no value moved, so the uk-candidate-eval scoring register is
re-frozen before the next national solve. The high-value home stock still names `735820c`: its
TS054 tenure, OBR share and HPSSA facts are the same on `abf0921`, so it was not rebuilt.

The `200bf6d` re-pin (microcosm#1359, PolicyEngine/chronicle#381 via #384, on top of `abf0921`)
brought the UK excise facts: HMRC's Alcohol Bulletin clearances by product, ABV band, duty point
and relief, the Tobacco Bulletin clearances, HMRC's betting and gaming duty receipts and Machine
Games Duty liabilities and both bulletins' duty receipts, the Gambling Commission's industry
statistics for Great Britain (gross gambling yield by sector, activity and betting event, turnover,
gaming machines and lottery sales), and the OBR March 2026 receipts lines for alcohol, tobacco and
betting and gaming duties beside its alcohol and tobacco clearances. It also replaced the June 2026
Consumer Trends edition with September's (chronicle `a8c4a6c4`), whose revisions move every
Consumer Trends row the feed carries (1,502,291 rows, up 2,990; the schema digest is unchanged).

A new vendored resource, `excise_facts.json`, carries the 98 FY2024-25 rows the LCFS excise step
reads. The other vendored resources carry the same rows under the new feed identity, except
`ons_household_expenditure_facts.json`, whose 93 rows take the September values. Compiled values
move only for the three Consumer Trends rows the contract reads:

- the bound calendar-2024 household road fuel (07.2.2), from GBP 37.025bn to GBP 35.460bn
  (−4.2%);
- the measured calendar-2025 electricity (04.5.1), from GBP 26.522bn to GBP 28.840bn;
- the measured calendar-2025 gas (04.5.2), from GBP 15.339bn to GBP 18.958bn.

The national surface also gains the five OBR excise rows, measured at FY2024-25 and held out of
the objective; the national receipt lists them as ledger-only.

On the local surface, the reference files and the compile-parity receipt are byte-identical, and
the membership moves only its feed label.

Both surfaces were regenerated from cuts of the pinned artifact:

- national generator and parity: the constituency, MSOA and county rows dropped (931,024 rows);
- local generator and parity: the constituency and local-authority rows, plus the
  statistical-scope rows other than small areas (884,729 rows). The latter carry the Scottish BRMA
  rents microcosm#1262 binds; a cut without them fails the local generator on those rows.

The regeneration diffs above are the check on both cuts.

The national register version moves with the five new references, so the uk-candidate-eval scoring
register is re-frozen before the next national solve. The high-value home stock still names
`735820c`: its inputs are the same on `200bf6d` (the feed-gated fingerprint check passes), so it
was not rebuilt.

The `272c987` re-pin (microcosm#1359, PolicyEngine/chronicle#391, on top of `200bf6d`) brought the
Gambling Commission's Gambling Survey for Great Britain 2025 tables: the share of adults who gambled
in the past four weeks and the past twelve months by sex, age band, country and English region, by
activity and channel, and the number of activities, with each table's unweighted bases (1,024
facts; 1,503,315 rows). The merge commit's tree is the pull request head's (`6269a88`), merged onto
an unmoved base, so the artifact was built from that head's bundle and carries the merge commit's
digests.

A new vendored resource, `gambling_participation_facts.json`, carries the 426 Great Britain
participation rows the LCFS `top_up_gambling_participation` step reads. The other vendored resources
carry the same rows under the new feed identity. No compiled value moves on either surface: the
national and local reference files are byte-identical, the membership moves only its feed label,
and both compile-parity receipts are unchanged. Both surfaces were regenerated from the national
and local cuts, as for `200bf6d`. No reference moves, so the national register version does not
either. The high-value home stock still names `735820c`: the addition touches none of its inputs.

The `53815b2` re-pin (microcosm#1418 PR C, the merge of PolicyEngine/chronicle#394, on top of the
`0b721a4` merge of PolicyEngine/chronicle#392) brought SPI 2023-24 Table 3.10 and the OBR's October
2026 EFO beside March's, with #392's HMRC ISA statistics (1,511,063 rows; the schema digest is
unchanged). The merge commit's tree is the pull request head's (`2ba21f3`), merged onto an unmoved
base, so the artifact was built from that head's bundle and carries the merge commit's identity.

A new vendored resource, `obr_savings_income_growth_facts.json`, carries the eight October 2026 EFO
Table 4.5 savings income growth rates the SPI Table 3.7 interest and other-income rows now grow by.
The other vendored resources, and the constituency energy resource rebuilt beside them, carry the
same rows under the new feed identity. On the national surface only the intended values move: the
13 interest rows (up 13.4%), 13 other-income rows and 16 Table 3.10 rows, whose zero band and bands
from £10,000 are signed out row by row. October's edition starts the OBR lines at FY2025-26, so the
targets that window FY2024-25 and FY2025-26 into calendar 2025 still resolve to March's facts;
`obr.winter_fuel_allowance`, which reads FY2025-26 alone, matched both editions and is pinned to
March's expenditure table (`source_table`). On the local surface the statuses and the reference
file are unchanged, and the membership moves its feed label and the DESNZ gas cells, which return
to the Energy Trends level in the same PR.

The national register version moves with the new references, so the uk-candidate-eval scoring
register is re-frozen before the next national solve. The high-value home stock still names
`735820c`: its inputs are the same on `53815b2` (the feed-gated fingerprint check passes), so it
was not rebuilt.

The ISA subscriptions (microcosm#1415, PolicyEngine/microcosm#1421) then vendored a new resource
from the same `53815b2` artifact: `hmrc_isa_statistics_facts.json`, the 1,074 rows of #392's ISA
statistics the ISA subscriptions stage and the Lifetime ISA anchor read. None is a calibration
target, so no reference moves for it. That pull request first pinned #392's head (`e56af9a`) and
then its merge (`0b721a4`), and took `53815b2` when PR C merged first.

The `08962f1` re-pin (PolicyEngine/microcosm#1430, the merge of PolicyEngine/chronicle#399 on top
of the `7d5d627` merge of PolicyEngine/chronicle#396) brought HMRC's benefits in kind statistics of
July 2026 (544 facts) and the UK facts of PolicyEngine/chronicle#395 (1,076). It also carries
PolicyEngine/chronicle#397, María's rule of 30 October that of two EFO editions' numbers for one
line and year Chronicle keeps the later, so the March 2026 edition drops the 427 record sets the
October 2026 edition also publishes (1,512,256 rows; the schema digest is unchanged). The merge
commit's tree is the pull request head's (`ac9d7bb`), so the artifact was built from that head's
bundle and carries the merge commit's identity.

A new vendored resource, `hmrc_benefits_in_kind_facts.json`, carries the 96 2024-25 rows the
company cars stage reads. The other vendored resources, and the constituency energy resource
rebuilt beside them, carry the same rows under the new feed identity.

After #397 no EFO edition carries both years of a calendar-2025 window: March keeps each line's
FY2024-25 outturn and October carries FY2025-26 on. The 19 OBR rows that window the two years
declare `source_table_by_opening_year`, which takes each year from the table that carries it
(María's ruling of 2026-10-31; `docs/uk-income-anchors-280.md`), as do the three council tax nation
rows of PolicyEngine/microcosm#1422 and the fuel duties row, which is signed out of the references:
23 in all. The 19's values move with October's outturns: fifteen by under 1%, with domestic rates +3.2%, Pension Credit +2.3%, Jobseeker's
Allowance −2.5% and SDLT −1.2%. `obr.winter_fuel_allowance` drops its pin to March's expenditure
table and reads October's FY2025-26 outturn (+0.02%). Three report-only diagnostics pinned March's
FY2025-26 forecasts by fact key: `obr.capital_gains_tax`, `obr.state_pension` and the `obr.ni`
total. They now pin October's outturns (`required_assertion: observation`). The test feed
fixture's three captured March FY2025-26 rows (income tax, incapacity benefits and capital gains
tax) give way to October's.

The national membership also catches up with policyengine-uk 2.164.1's October-EFO economic
assumptions. PolicyEngine/microcosm#1421 locked them after PolicyEngine/microcosm#1420 had
generated the membership, so the 21 SPI rows grown by an OBR per-head index still carried the
old factors there: the eight Table 3.10 self-employment bands move −0.55% (mixed income per
head), and the thirteen dividend bands by under 0.001% (GDP per head). The national compile-parity
receipt already carried their new values. No other national value moves. The receipt moves the 19
windowed values and gains two drift rows, domestic rates and Winter Fuel, which had equalled the
frozen incumbent. The OBR rationales of the parity tool name the two editions, and Winter Fuel has
a rationale of its own.

On the local surface the reference file and the compile-parity receipt are byte-identical. The
membership moves only its feed label and the 1,263 DESNZ keys, and the census restates the pin.
Both surfaces were regenerated from cuts of the pinned artifact, as for `200bf6d` (national
940,989 rows, local 885,543).

The national register version moves with the OBR values (the SPI rows already compiled at their
new values), so the uk-candidate-eval scoring register is re-frozen before the next national
solve. The 23 maps name
EFO editions, so a later EFO moves them: once Chronicle keeps a newer edition's FY2025-26,
October's number leaves the feed and the windows refuse until their maps name the new table. The
high-value home stock still names `735820c`: its inputs are the same on `08962f1` (the feed-gated
fingerprint check passes), so it was not rebuilt.

The `6475380` re-pin (PolicyEngine/microcosm#1490's occupation targets, the merge of
PolicyEngine/chronicle#411 on top of `08962f1`) brought the UK facts of
PolicyEngine/chronicle#407 (73,039 rows): the ONS Annual Population Survey's people in employment
by SOC 2020 major and sub-major group (Nomis APS218, for April 2024 to March 2025, January to
December 2025 and April 2025 to March 2026) and ASHE Table 2's gross weekly and annual pay by
occupation (the 2024 and 2025 revised editions and the 2026 provisional one). It also moved the
rows to `chronicle.consumer_fact.v5` (PolicyEngine/chronicle#377, one label per dimension value):
where Chronicle's register of dimension value labels carries a value, `dimension_value_labels`
and `layout.groupby_value_label` carry the register's label, and the source package's own wording
moves to an optional `package_dimension_value_labels`. Microcosm declares the v5 row contract
beside v1 to v4; the per-row id is carried, never gated on, and labels never enter a fact key
(1,585,295 rows; the schema digest moves to `acd33a09…`). A row-by-row diff of the two artifacts
finds no row dropped and no value moved: 183,848 rows change display labels only, mostly the sex
(155,088) and property type (27,697) labels. The merge commit's tree differs from the pull request
head's, so the artifact was built from the merge commit itself.

No compiled value moves on either surface. The national and local reference files and both
compile-parity receipts are byte-identical. The national membership moves only its feed label,
and the local membership its feed label and the 1,263 DESNZ constituency keys, whose derived fact
keys hash the feed identity. The vendored resources carry the same rows under the new feed
identity, as does the DESNZ constituency resource (the same 2,526 rows and values, matched on
their source record ids); the census restates the pin, and the charter-H2 fixture moves the
parameters of the 19 stages that bind vendored resources. Both surfaces were regenerated from cuts
of the pinned artifact, as for `200bf6d` (national 1,014,028 rows, local 885,543).

The national register version was not recompiled for this entry: it hashes each spec's metadata
and hierarchy, so the v5 labels may move it on display metadata alone, and the occupation
targets that follow this pin move it in any case. The uk-candidate-eval scoring register is
therefore re-frozen before the next national solve. The high-value home stock still names
`735820c`: its inputs are the same on `6475380` (the feed-gated fingerprint check passes), so it
was not rebuilt.

The `8045b13` re-pin (PR2 of the November event-data plan, microcosm#1095) is Chronicle main
after PolicyEngine/chronicle#423, #424 and #425, PolicyEngine/chronicle#420's facts for the
November UK events: the young people batch (ONS NEET, the LFS A06 tables, PAYE RTI by age, ASHE
Table 6, HMRC's employer NICs age reliefs, DWP's UC people by age and conditionality regime), the
PIP batch (DWP's Pathways to Work PIP points and PIP cases with entitlement) and the Scottish
batch (HMRC's Scottish income tax outturn statistics 2024-25, the Scottish Government's social
security caseloads and spending). It also carries what main merged after `6475380`:
PolicyEngine/chronicle#413's UK area inputs, #415's land value inputs (VOA's council tax stock of
properties 2026, MHCLG's council tax collection and QRC4 for 2025-26, EPC, land value estimates,
dwelling density and the market value survey, ONS land under buildings) and #421's NRS data zone
dwelling bands (2,091,616 rows). The rows stay `chronicle.consumer_fact.v5`. A row-by-row diff of
the two artifacts finds no row dropped and no value moved: 506,321 rows are new, and 14,784 NRS
data zone rows change only their record-set spec hash.

No compiled value moves on either surface. The national and local reference files and both
compile-parity receipts are byte-identical. The national membership moves its feed label and the
candidate counts of MHCLG's council tax band stock by region, where VOA's 2026 stock adds
candidate facts and no resolution changes; the local membership moves its feed label and the
1,263 DESNZ constituency keys. The vendored resources carry the same rows under the new feed
identity, as does the DESNZ constituency resource (the same 2,526 rows and values, matched on
their source record ids); the census restates the pin, and the charter-H2 fixture moves the
`stage_contract_sha256` of the 19 stages that bind vendored resources. Both surfaces were regenerated from
cuts of the pinned artifact (national 1,496,807 rows, local 1,179,396). The high-value home stock
still names `735820c`: its inputs are the same on `8045b13` (the feed-gated fingerprint check
passes), so it was not rebuilt.

On the 24 GiB Mac this feed was built with CPython's cyclic garbage collector off for the
consumer-artifact step, and the regeneration ran its Python steps the same way: both hold every
row in memory (about 50 GB footprint for the artifact), and the collector's passes over the
swapped heap stalled the first artifact run for an hour. The rows are acyclic, so the outputs are
the same.

The `81caed75` re-pin (PR3 of the November event-data plan, microcosm#1095) is Chronicle main
after PolicyEngine/chronicle#436, which adds Scotland's second homes and empty dwellings, QEP
payment methods, council tax Bands I and J and £1m sales (2,094,003 rows, under the same row
contract). Two vendored resources move content. `scotgov_band_d_liability_facts.json` gains the
Scottish Government's counts at September 2024 of Scotland's chargeable dwellings (2,602,545),
second homes (21,606) and empty homes liable for council tax (43,538), which B11's
main-residence share reads. The new `dwp_uc_lcwra_households_facts.json` holds Great Britain's
paid and nil LCWRA households for each month of 2025, which B3's joint fit reads, and the country
package declares it. Every other vendored resource changes only its pin stamps, and the DESNZ
constituency resource keeps the same 2,526 values, with new input digests.

The national references and membership gain the 13 rows PR3 adds (1,710 active references for
591 contract targets), and the national compile-parity receipt lists them as ledger-only. No
other target's compiled value moves, so the feed changes nothing outside PR3's items. The local
references and membership change only their feed label, and the local census and the release
input coverage manifest only their source digests. The charter-H2 fixture moves the stage
contract hashes of the stages that read A3's care tab, A3 (f)'s UC carer element column and B3's
resource, and regenerates byte-identically. The high-value home stock's feed inputs pass on the
new pin, so it was not rebuilt.

The `4ce631f5` re-pin (microcosm#1524, the merge of PolicyEngine/chronicle#439 on top of
`81caed75`) adds ONS's dwellings by sector from the two balance sheets, its gross and net capital
stocks of dwellings and Census 2021 TS054 by MSOA: 66,230 rows, 2,160,233 in all, under the same
row contract. The merge adds no file to #439's head `86ae4d49` (the same tree); the artifact is
built from `4ce631f5`. Every vendored resource changes only its pin stamps, and the DESNZ
constituency resource keeps its 2,526 values, with new keys and input digests.

The same change rebuilds the high-value home stock, because the census tenure shares now sum
TS054's two social-rent rows (they kept only the last since microcosm#1240). Its private-sector
counts fall by about 10% to 12% (England's homes over £2 million from 193,201 to 169,605), and the
stock records its feed-inputs fingerprint on this feed (`8f9c40ee…`). So the national references
move only the values of the three regional high-value homes targets
(`microcosm.high_value_homes.over_*_by_region`; 1,710 active references, as before), and the
national compile-parity receipt moves their 28 rows. In the local references, ten authority cells
fall below the `hvcts_la_household_floor` of 400 homes and move from active to signed deferred
(27,157 active), and the local receipt moves 340 high-value homes rows and drops those ten. The
local census and the release input coverage manifest change only their digests. The charter-H2
fixture moves the `stage_contract_sha256` of 22 stages: the 19 that bind vendored resources and
the three property stages that bind the stock. The stock cells (microcosm#1524) read E46Y, MJF8,
MJF7 and TS054 by MSOA from this feed. The regional targets' values move, so the frozen scoring
register of the candidate evaluation (uk-candidate-eval) is due to be re-frozen before the next
national solve.

The `e4d46c93` re-pin (microcosm#1717) is the merge of PolicyEngine/chronicle#450 into Chronicle
main. It adds ONS Family Spending, financial year ending 2025: mean weekly household expenditure
by commodity group, with each decile's weighted households and sample size, by equivalised disposable
income decile on both equivalence scales and by gross income decile. That is 487 rows, 2,160,837 in
all, under the same row contract. The merge commit's tree is the pull request head's (`4e7d7746`),
merged onto an unmoved base (`ece6bb29`), so the artifact was built from that head's bundle and carries
the merge commit's identity. It follows `15040ea5` (2,160,350 rows, PolicyEngine/chronicle#443),
whose rows are all byte-identical in it. Chronicle main's other merges since then add no UK facts: #445
registers CenTax's childcare workbook raw-only, and #448 is US. The new
`ons_family_spending_income_decile_facts.json` holds Table 3.1E's deciles on the updated OECD-modified
scale and all households (133 rows). It is the official reference the LCFS decile receipt reads, and
the country package declares it. Every other vendored resource changes only its pin stamps. The DESNZ
constituency resource keeps its 2,526 values, with new keys and input digests.

The national references and both compile-parity receipts are byte-identical. The national membership
changes only its feed identity. The local membership also moves the DESNZ cells' derived fact keys. The
local references gain the hierarchy category `microcosm.centax_childcare_parents`, which microcosm#1399
declared after they were last generated; no reference changes. The local census, the validation-level
register and the release input coverage manifest change only their source digests. The charter-H2
fixture moves the stage contract hashes of the 21 stages that bind vendored resources, and regenerates
byte-identically. The high-value home stock and the conditioned atomic-area supports pass their
feed-input checks on the new pin, so neither is rebuilt.

The `5eae9a7b` re-pin (microcosm#2116) is the merge of PolicyEngine/chronicle#498 into Chronicle
main. The same branch first re-pinned to `0aba8c73`, the merge of PolicyEngine/chronicle#494. Main
gets both re-pins in one merge, so this entry covers the whole move from `e4d46c93`.

PolicyEngine/chronicle#494 adds two Welsh packages from StatsWales exports that Chronicle already
pins, 3,154 facts in all. The first gives the average Band D council tax and its county council,
community council and police elements, for Wales and its 22 billing authorities from 1996-97 to
2026-27 (2,970 facts). The second gives the CT1 council tax base (line E5) and the Band D equivalents
before the collection rate (line E1) for 2023-24 to 2026-27 (184 facts).

PolicyEngine/chronicle#498 adds 888 English facts from MHCLG's Council Tax levels set by local
authorities in England, Table 10, for England's 296 billing authorities. Line 4, the council tax
base after the council tax reduction scheme, comes for 2025-26 and 2026-27 (592 facts). Line 17, the
average Band D for the area of the billing authority, comes for 2025-26 from the 2025-26 table (296
facts). These replace the 2025-26 rows of the 2026-27 table, which read line 16(d), the 2026-27
combined authority precept, and were 0 for 272 authorities. Table 10 prints lines 16 and 17 for its
own year only.

That is 2,164,583 rows in all, under the same row contract. A row-by-row diff with `e4d46c93` finds
3,746 more rows: the 3,154 Welsh facts and the 592 facts of line 4. The 296 replaced rows keep their
semantic keys. No other value moves, and the other 2,072 rows of England's 2026-27 table change only
their record-set spec hash. The council tax collection check reads the new facts to carry a published
total to a later year; no build reads them. The land leaf reads each nation's 2026-27 Band D by its
table's spec (`levels_england.fy2026`, `levels_wales.band_d`), so it still sees one row per
authority.

The national and local references and both compile-parity receipts regenerate byte-identically. The
national membership moves its feed label and the candidate counts of two groups of dwelling stock
targets. Each of the ten Welsh targets matches 140 more facts. In each of the nine English targets,
each regional candidate matches one more fact for each of its billing authorities at or before the
target period, and two more overall: line 4 for 2025-26 and 2026-27. Every target resolves to the same
fact. The local membership moves its feed label and the 1,263 DESNZ constituency keys, each to the
same record. Every vendored resource changes only its pin stamps, and the DESNZ constituency resource
keeps the same 2,526 rows and values, with new keys and input digests. The local census, the
validation-level register and the release input coverage manifest change only their source digests.
The charter-H2 fixture moves only the stage contract hashes of 24 stages. The high-value home stock
and the conditioned atomic-area supports pass their feed-input checks on the new pin, so neither is
rebuilt. The two slowest feed checks, `test_uk_ledger_fact_vendoring.py` and
`test_uk_target_references.py`, ran on `0aba8c73` and not again on `5eae9a7b`: the second move
changes only English council tax rows that no build reads.
