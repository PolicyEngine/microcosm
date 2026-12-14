# Congressional-district vintage crosswalks (117th → 119th, 118th → 119th)

Each packaged crosswalk is a versioned, population-weighted map from the
districts of one source plan to the **119th-Congress** districts (the current
Microcosm CD surface that `policyengine.py` consumes). There is one crosswalk
for each source plan, because the IRS SOI congressional-district file of each
tax year is on the plan of the Congress in office in that year:

| File | Source plan | IRS SOI district file | Other use |
|---|---|---|---|
| `congressional_district_vintage_crosswalk.csv` | `117th_congress` | tax year 2022 | `tools/build_us_multispine_pool.py` pins its digest and reads it under either location rule; Route A's `block_v1` base passes it |
| `congressional_district_vintage_crosswalk_118_to_119.csv` | `118th_congress` | tax year 2023 | the target compile's default, and Route A's `legacy` base passes it: the pinned feed's district file is tax year 2023 |

`microcosm.build.us_runtime.congressional_district_vintage`
(`translate_congressional_district_facts_to_current_vintage`) translates the
old-plan SOI CD facts onto the current district set with one of them, per
[PolicyEngine/microcosm#205](https://github.com/PolicyEngine/microcosm/issues/205).
A compile translates the district facts of one plan. It reads the plan from
the crosswalk's source ids, and it refuses a district fact of another plan
with a message that names the packaged crosswalk of the fact's plan
(`packaged_congressional_district_vintage_crosswalk_path`). The default
crosswalk is the packaged crosswalk of the pinned feed's district file
(`DEFAULT_CONGRESSIONAL_DISTRICT_SOURCE_PLAN`); a test ties the two.

Columns:

- `source_geography_id` — a source-plan district (`5001700US` for the 117th
  plan, `5001800US` for the 118th, + state FIPS + district, at-large/delegate
  `00`). One crosswalk holds the districts of one plan.
- `target_geography_id` — 119th-Congress district (`5001900US` prefix, same
  geoid convention).
- `pair_population` — the 2020 P.L. 94-171 population of the blocks shared by
  the pair; per-state sums conserve the 2020 state totals exactly.
- `weight` — `pair_population` divided by the source district's total assigned
  population: the normalized share, **summing to 1.0 per source district in
  the raw file** (loader-enforced to 1e-9 for the packaged artifact).

The translated CD targets are **derived build artifacts, never Ledger facts** —
the fact-vs-computed boundary of
[PolicyEngine/ledger#71](https://github.com/PolicyEngine/ledger/issues/71). The
crosswalk itself is regenerable from primary Census sources and carries its own
lineage; the same declared-consumer-side-transform pattern applies to the
Belgian NIS-code vintage work in
[PolicyEngine/ledger#69](https://github.com/PolicyEngine/ledger/issues/69).

## How it is built

Regenerate the 117th crosswalk with:

```
uv run --python 3.13 --package microcosm-build --group dev python \
    tools/build_us_congressional_district_vintage_crosswalk.py \
    --cd-plan-registry build/us/us_cd_plan_registry_2020.npz \
    --out packages/microcosm-build/src/microcosm/build/us_runtime/data/congressional_district_vintage_crosswalk.csv
```

and the 118th crosswalk with `--source-plan 118th_congress` and
`--out .../congressional_district_vintage_crosswalk_118_to_119.csv`.

The builder reads the US block -> congressional-district plan registry
(`../US_CD_PLAN_REGISTRY.md`). It takes the pinned registry, or a registry of
some of its plans whose blocks, population, population source files and the
sources and summary of each plan equal the pinned receipt's
(`check_cd_plan_registry_plans_against_receipt`); it refuses any other file.
The 118th crosswalk was built from a registry of the 118th and 119th plans
(`--plans 118th_congress,119th_congress`), which needs only Census files. Its
provenance records that check. The method is a **block overlay** of two of the
registry's plans on the same 2020 census blocks:

| Role | Registry plan | Underlying source |
|---|---|---|
| Old (117th) district of each 2020 block | `117th_congress` | 2020 Block Assignment Files, `CD` layer; North Carolina carried from its 2019 plan |
| Old (118th) district of each 2020 block | `118th_congress` | 118th Congressional District BEF (`cd118.zip`) |
| Current (119th) district of each 2020 block | `119th_congress` | 119th Congressional District BEF (`NationalCD119.txt`) |
| Weight | the registry's `population` | 2020 P.L. 94-171 `POP100` per block |

The 2020 Block Assignment Files carry the **116th-Congress plans** on 2020
tabulation blocks. Census reports North Carolina as the only state whose
districts changed between the 116th and 117th Congress. Its 117th districts
are the 2019 remedial plan, which the registry carries onto 2020 blocks from
the General Assembly's block file. On 2020 blocks the 2016 and 2019 North
Carolina plans put only 55% of the state's population in the same district.
An earlier build read the BAF layer directly and so mapped North Carolina's SOI
districts through the 2016 plan; only North Carolina's rows changed when the
builder moved to the registry. Joining the old and current assignments on the
same 2020 blocks, weighted by 2020 block population, redistributes each old
district's population across the current districts it overlaps.

The 118th and 119th plans share the 2020 apportionment. They differ only in
the five states Census lists as redrawn for the 119th Congress (Alabama,
Georgia, Louisiana, New York and North Carolina), so the 118th crosswalk
splits districts in those states only and maps every other district to its
own number.

**Population is the correct default basis**: congressional apportionment and
one-person-one-vote redistricting are population operations, and equal-population
districts make an at-large state split ≈ evenly (e.g. Montana's old at-large
district splits 50/50 into MT-01/MT-02). ACS income/tax proxy weights for
*fiscal* targets are a documented future refinement (#205).

Each crosswalk's `.provenance.json` (written by the builder) records the
registry's SHA-256 and the source plan's known deviations, plus the crosswalk
SHA-256 and full per-state population conservation. Every underlying Census
and General Assembly source file, with its URL and SHA-256, is in the
registry's receipt, `../us_cd_plan_registry.provenance.json`.

## Geoid conventions

Old geoids use the source plan's prefix (`5001700US` or `5001800US`) and
current geoids `5001900US`; the last four characters are `state_fips +
district` (`SSDD`). At-large states and the DC non-voting delegate normalize to
district `00` (the repo-wide convention shared with `block_ladder_sources`), so
DC is `…US1100` on both sides.

## Conservation and coverage (current builds)

- 117th crosswalk: 1,449 rows; **436 source districts → 436 current
  districts** (the full 119th Congress set, including one-district states and
  DC). The issue's shrinking-state districts (CA-53, IL-18, MI-14, NY-27,
  OH-16, PA-18, WV-03) appear only as **sources** and are redistributed into
  current districts; the growing-state districts (CO-08, FL-28, MT-02, NC-14,
  OR-06, TX-37, TX-38) appear as populated **targets**.
- 118th crosswalk: 559 rows; 436 source districts → 436 current districts.
- In both, every populated 2020 block in all 50 states + DC is covered:
  **331,449,281 people**, with **zero** unmatched or cross-state population.

Because each `weight` is its pair's share of the old district's population
(`pair_population` over the source total, so weights sum to 1 per source), the
translation redistributes old-vintage totals across current districts and
**conserves state and national totals exactly** before any period uprating — the
#205 acceptance property.
