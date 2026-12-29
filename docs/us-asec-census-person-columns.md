# Census person columns the 2022/2023 ASEC inputs lack (#720, layer 1)

Status as of 2026-09-23, branch `us-asec-720-coverage-recodes` (stacked on
`us-spm-role-stage`, #959). Code: `microcosm.build.us_runtime.asec_census_person_columns`.

## The defect

The base pools three processed CPS ASEC inputs, pinned in
`us_runtime/asec_sources.py`:

| income year | file | SHA-256 | person rows | `NOW_*` recodes |
|---|---|---|---:|---:|
| 2022 | `census_cps_2022.h5` | `7ccca976…` | 146,133 | 2 of 18 |
| 2023 | `census_cps_2023.h5` | `cb578173…` | 144,265 | 2 of 18 |
| 2024 | `census_cps_2024.h5` | `ec36604c…` | 142,125 | 18 of 18 |

Added 2026-09-27: income year 2025 (`census_cps_2025.h5`, `4c5a3218…`,
134,729 person rows) carries all 18 recodes and every reviewed column below;
in a default-pool (2023-2025) source construction the restore added nothing
for 2025 and verified all 11 reviewed columns equal to `pppub26.csv`. Income
year 2022 has left the default pool (`docs/us-asec-source-pins.md`).

The 2022 and 2023 files were extracted with an older column list. Besides 16
`NOW_*` at-interview coverage recodes they lack `A_EXPRRP`, `PTOTVAL`,
`A_ENRLW`, `A_FTPT`, `A_FAMREL`, `A_FAMTYP` and `PECOHAB`; the 2022 file also
lacks `LKWEEKS`. `asec_pool.pool_asec_sources` concatenates the per-year
person tables, so a column only the 2024 file carries is NaN on every
2022/2023 row, and each reader treats NaN as "no" or zero:

- `cps_carried._fill_health_coverage_inputs` maps seven reported-coverage
  flags from `NOW_*` codes. They were False for every 2022/2023 person, and
  the #744 gate (`us_reported_coverage_vintage_signal_gate`) refused route A's
  release with 14 failures (seven flags times two vintages).
- `asec_pool._with_relationship_recode` found no `A_EXPRRP` for those years
  and derived one from line, spouse and parent pointers; it never produces the
  Census partner/roommate code (13) and differs from Census's own recode for
  about 14% of 2022/2023 persons.
- microunit's tax-unit construction (fed by `microcosm.frame.units`) read
  `PTOTVAL` as 0 and saw no enrollment (`A_ENRLW`, `A_FTPT`) for those years;
  `eligibility_inputs` set `is_full_time_college_student` False for all of
  them.

## The fix

The official Census archives the inputs were extracted from are already pinned
build inputs. The base stage passes them as `--asec-education-source`, and
`spm_role_source.ASEC_SPM_ROLE_SOURCES` pins each archive's SHA-256 and its
person member's name, size and SHA-256. `restore_asec_census_person_columns`
runs in `asec_pool._prepare_year_input` for each vintage. It runs straight
after the H5 is read, before the relationship recode and before any
smoke-household limit. It appends every reviewed column the H5 lacks, reads
those columns from that year's pinned member, and joins them on exact
`PERIDNUM`. It uses `spm_role_source.read_pinned_asec_person_columns`, the SPM
role stage's own reader. That reader now takes a column list, and its default
read is unchanged.

`build_us_puf_support_base.py` and `build_us_asec_pooled_source_base.py` bind
every pooled year to its Census person file. They use the
`--asec-education-source` mapping or, for an unmapped year, a fetch from the
official archive that is verified against the same pins. They resolve the
file the same way the SPM role stage does. Every base built from `--asec-h5`
inputs therefore carries the columns. The source-construction frame, the
`asec_raw_stage` checkpoint, pre-clone enrichment and the export all see them.

### Refusals (`AsecCensusPersonColumnsError`, a `ValueError`)

The restoration refuses any of the following:

- The H5 lacks `PERIDNUM`, `PH_SEQ`, `P_SEQ`, `A_LINENO` or `A_AGE`. It also
  refuses repeated column names or a repeated row index.
- The archive or member fails its pins, or the member's person count differs
  from the pin.
- The member lacks a reviewed column. A reviewed column parses as anything but
  integers (a blank, a fraction or text), or a value falls outside the column's
  reviewed Census codes.
- A `PERIDNUM` is not an exact 22-digit string, or either side repeats one.
- An H5 person has no member row, or a member person is absent from the H5.
  The join must be one-to-one and total over the complete member.
- `PH_SEQ`, `P_SEQ`, `A_LINENO` or `A_AGE` disagree after the join.
- A reviewed column the H5 already carries has missing or non-integer values,
  or differs from the member on any row. Such a column is never overwritten.
  On 2024, where the H5 carries all eleven, this check validates the join on
  real data.
- Any existing H5 column changes position, dtype or value. This condition is
  checked explicitly, not asserted.

No value is predicted, imputed or defaulted.

## Column review

Start: the 24 columns the 2026-08-23 offline fix appended
(`_buildo-runtime/inputs/asec-720/receipt_720.json`). A column is restored
only if build code reads it. Readers come from a grep of `packages/*/src` and
`tools/` on 2026-09-23. `test_every_restored_column_cites_readers_that_really_read_it`
resolves every citation and requires the cited function or constant to name
the column.

| column | restored | reader, or why not |
|---|---|---|
| `NOW_CAID` | yes | `cps_carried._fill_health_coverage_inputs` → `has_medicaid_health_coverage_at_interview` (#1412; replaced `NOW_MCAID`, which combines Medicaid, CHIP and other means-tested coverage) |
| `NOW_NONM` | yes | same → `has_non_marketplace_direct_purchase_health_coverage_at_interview` |
| `NOW_CHAMPVA` | yes | same → `has_champva_health_coverage_at_interview` |
| `NOW_MIL` | yes | same → `has_tricare_health_coverage_at_interview` |
| `NOW_VACARE` | yes | same → `has_va_health_coverage_at_interview` |
| `NOW_OTHMT` | yes | same → `has_other_means_tested_health_coverage_at_interview` |
| `NOW_IHSFLG` | yes | same → `has_indian_health_service_coverage_at_interview` |
| `NOW_MRKS` | yes | `cps_carried.reported_subsidized_marketplace_coverage_at_interview` → `reported_has_subsidized_marketplace_health_coverage_at_interview` (#74; fresh pooled bases restore 2022–2023 vintages; the 2026-08-17 pre-#720 `asec_raw_stage` checkpoint pin keeps null 2022–2023 cells as unanchored until regenerated) |
| `A_EXPRRP` | yes | `asec_pool._with_relationship_recode` (the Census recode replaces the derived fallback); `frame.units.MICROUNIT_REQUIRED_COLUMNS` → microunit `_prepare_household_people` (tax-unit head choice); `acs_transfer._person_head_feature`; `us_late_producer_registry._transfer_input_inventory` |
| `PTOTVAL` | yes | `frame.units._is_microunit_optional_column` → microunit `_precompute_tax_unit_inputs` |
| `A_ENRLW` | yes | `frame.units._is_microunit_optional_column` → microunit `_is_full_time_student` |
| `A_FTPT` | yes | same; `eligibility_inputs.derive_us_eligibility_inputs_from_manifest` (`is_full_time_college_student`) |
| `NOW_MCAID` | no | Superseded by `NOW_CAID` (#1412): `NOW_MCAID` is the Census recode combining `NOW_CAID` (Medicaid), `NOW_PCHIP` (CHIP) and `NOW_OTHMT` (other means-tested coverage). `cps_carried._fill_health_coverage_inputs` reads `NOW_CAID` instead and refuses rows carrying `NOW_MCAID` without `NOW_CAID`. |
| `NOW_COV`, `NOW_DIR`, `NOW_MCARE`, `NOW_MRKUN`, `NOW_PCHIP`, `NOW_PRIV`, `NOW_PUB` | no | No build reader (except `NOW_MRKUN`, which `cps_carried.reported_unsubsidized_marketplace_coverage_at_interview` recovers on 2023 ASEC from `NOW_MRK` and `NOW_MRKS`). Restoring them would only widen the exported person table. A test fails if code starts reading an unread column. |
| `A_FAMTYP`, `A_FAMREL`, `PECOHAB` | no | Read only as optional cross-checks by the SPM role derivation (`spm_role_source._OPTIONAL_RAW_CHECKS`). That derivation reads this same member itself and derives the role from it, so restoring these columns would make the check compare the member with itself. #38's partner flag reads `PERRP` alone (see below), so it needs none of them. |
| `LKWEEKS` | no | Already restored for 2022, the only vintage without it, by `weeks_unemployed.fill_asec_2022_weeks_unemployed_source` from the same pinned `pppub23.csv`. The 2023 and 2024 inputs carry it. On the real run it equals the 8/23 file on all 146,133 rows. |

`CENSUS_TAX_ID` was never appended: the extractor derives it, and the Census
files do not carry it.

Beyond that receipt, `WEIND` and `WEMIND` (industry of the longest job last
year) are restored for #719, read by `org_wages.derive_us_org_occupation_inputs`.
No H5 vintage carries them, so every vintage gets them from its member, and
each vintage is checked against the industry identities. See
[`us-work-experience-columns.md`](us-work-experience-columns.md).

## Real-data evidence (2026-09-23, commit `39b8e7b63`)

The real-data run used route A's exact base inputs and flags
(`route-a/run-47976be6ce75/base-config.json`) with
`--stage source_construction` only. Its checkpoints are under
`_recovered/scratch-backup/893/overnight-20260923/asec-720-fix/`. The run took
69 s at 11.2 GB peak RSS. The inputs matched their pins: the H5 files
`7ccca976…`, `cb578173…` and `ec36604c…`, and the archives `d2e00025…`,
`cdb39cda…` and `318845a2…`.

### The #744 gate

The gate ran on `derive_us_cps_carried_inputs` of the ASEC raw-stage frame.
"Before" is route A's raw-stage checkpoint (commit `47976be6c`); "after" is
this branch. Note: these 2026-09-23 counts predate #1412 and measured `NOW_MCAID`
before `has_medicaid_health_coverage_at_interview` switched to `NOW_CAID`.

| | 2022 | 2023 | 2024 | gate |
|---|---:|---:|---:|---|
| Medicaid reporters, before | 0 | 0 | 24,844 | **FAIL, 14 failures** |
| Medicaid reporters, after | 28,184 | 26,367 | 24,844 | **PASS, 0 failures** |
| 2026-08-23 receipt | 28,184 | 26,367 | 24,844 | pass |

The other restored flags after the fix, as 2022 / 2023 / 2024 reporters:

- non-marketplace direct purchase: 8,666 / 8,435 / 8,486
- TRICARE: 3,882 / 4,318 / 4,413
- VA: 1,271 / 1,178 / 1,270
- IHS: 687 / 651 / 685
- CHAMPVA: 260 / 335 / 368
- other means-tested: 275 / 331 / 312

There are no nulls. `has_esi` and marketplace are unchanged. Every 2024
reported-coverage count is unchanged.

### Equality with the 2026-08-23 corrected inputs

- Restoring each pinned H5 as the pool does yields the corrected files'
  columns exactly, in value, dtype and row order, for all 11 restored columns
  in both 2022 and 2023. Every pre-existing column is identical too. The
  corrected files differ only in the 13 columns listed above as not restored.
- The whole raw-stage frame equals the 8/23 corrected raw-stage frame on
  every entity table: family, household, marital unit, person, SPM unit and
  tax unit, including the 226,102 tax units. It also matches on all 176
  shared person columns except exactly the 12 unrestored columns the 8/23
  frame also carried. `LKWEEKS` is identical.
- On 2024 the H5 carries all eleven columns, and all eleven were verified
  equal to `pppub25.csv` on 142,125 persons.

### Structural effect (intended; flag for downstream)

| | before | after |
|---|---:|---:|
| tax units, all vintages | 231,007 | 226,102 |
| tax units 2022 / 2023 / 2024 | 78,221 / 78,089 / 74,697 | 75,797 / 75,608 / 74,697 |
| tax units per person 2022 / 2023 / 2024 | 0.535 / 0.541 / 0.526 | 0.519 / 0.524 / 0.526 |
| 2022 / 2023 persons whose `A_EXPRRP` changes | — | 20,595 / 20,561 |
| `A_EXPRRP == 13` persons 2022 / 2023 | 0 / 0 | 4,312 / 4,387 |

Household, family, SPM-unit, marital-unit and person counts are unchanged, as
is every 2024 value. The 8/23 run produced the same 226,102 tax units. The
older vintages' tax-unit rate moves toward the 2024 rate, which always used
the Census recode.

## Coverage

- Covered: every `tools/build_us_puf_support_base.py` run that pools
  `--asec-h5` inputs, in both staged and monolithic runs and with a support
  spine spec, and `tools/build_us_asec_pooled_source_base.py`.
- Covered only after regeneration: `tools/build_us_multispine_pool.py` reads
  the SHA-pinned `asec_raw_stage.checkpoint.h5` that the base's source
  construction writes. A checkpoint built before this change keeps the hole,
  and the #744 gate refuses a release built from it.
- Not affected: `--base-h5` builds, which start from an existing frame, and the
  enrichment and qualification lanes, which start from published parents
  (`build_us_spm_role_enrichment.py`,
  `build_us_acs_donor_receipt_qualification.py`). ACS-spine rows come from ACS
  PUMS, not these H5 files.
- Unchanged: the #744 gate and poverty and SPM outcomes (neither a target nor
  a gate). With the Census recode restored, `A_EXPRRP == 13` appears in every
  vintage, but it still conflates partners and roommates, so nothing reads it
  as partner status. #38 retired the old `is_unmarried_partner_of_household_head`
  exclusion by restoring `PERRP` instead (below).

## Columns added for the ESI premium stage (#454)

Added 2026-10-10. The `meps_esi_premiums` stage
(`docs/us-esi-employer-premiums.md`) reads six Census person columns that
**none** of the four pinned inputs carries, the 2024 and 2025 files included,
so the restoration appends them for every pooled vintage and never has an
input copy to verify against.

| column | restored | reader |
|---|---|---|
| `NOW_OWNGRP` | yes | `esi_premiums._esi_person_codes` → the current employment-based policyholder |
| `NOW_HIPAID` | yes | same → employer paid all, some or none of the premium |
| `NOW_GRPFTYP2` | yes | same → coverage tier (family, self plus one, self-only) |
| `NOW_GRPFTYP` | yes | same → cross-checked against `NOW_GRPFTYP2` |
| `PEMLR` | yes | same → employed at interview |
| `NOEMP` | yes | same → employer size band |

The reviewed domains are the Census API codebooks for survey years 2023 to
2026 (`api.census.gov/data/<year>/cps/asec/mar/variables/<column>.json`),
which are identical across the four years for each column. The data also
carry `PEMLR == 0` (children and Armed Forces), which the codebooks omit, so
the `PEMLR` domain is 0 to 7.

Observed in the pinned person members (rows, by exact `PERIDNUM` join):

| income year | member | persons | policyholders (`NOW_OWNGRP` 1) | `NOW_HIPAID` all / some / none | `NOW_GRPFTYP2` family / self plus one / self-only | employed (`PEMLR` 1-2) |
|---|---|---:|---:|---|---|---:|
| 2022 | `pppub23.csv` | 146,133 | 39,838 | 8,470 / 27,889 / 3,479 | 10,677 / 7,652 / 21,509 | 68,695 |
| 2023 | `pppub24.csv` | 144,265 | 39,161 | 7,843 / 28,047 / 3,271 | 10,393 / 7,386 / 21,382 | 68,511 |
| 2024 | `pppub25.csv` | 142,125 | 38,554 | 7,748 / 27,378 / 3,428 | 10,176 / 7,228 / 21,150 | 67,436 |
| 2025 | `pppub26.csv` | 134,729 | 36,185 | 7,449 / 25,717 / 3,019 | 9,623 / 6,806 / 19,756 | 63,429 |

In every member the payment-status and tier counts sum to the policyholder
count, and everyone else carries 0 in both. The stage refuses a frame where
that does not hold.

The older note that the 2024 and 2025 inputs "carry all 18" `NOW_*` recodes
counts the coverage-type recodes reviewed for #720. `NOW_OWNGRP`,
`NOW_HIPAID`, `NOW_GRPFTYP` and `NOW_GRPFTYP2` were never among them.

## Column added for the unmarried-partner flag (#38)

Added 2026-12-01. The `relationship_inputs` stage sets
`is_unmarried_partner_of_household_head` from `PERRP`, the expanded
relationship to the reference person, as the retired derivation did
(archived commit `42ed5d45c56df80d754fbe24cce21cfeb8d05cbe`,
`datasets/cps/cps.py` lines 1214-1221). No pinned input carries `PERRP`, the
2025 file included, so the restoration appends it for every pooled vintage.

| column | restored | reader |
|---|---|---|
| `PERRP` | yes | `relationship_inputs.derive_us_relationship_inputs_from_manifest` → `is_unmarried_partner_of_household_head` is `PERRP` in {43, 44, 46, 47} |

The Census API codebooks for survey years 2023 to 2026
(`api.census.gov/data/<year>/cps/asec/mar/variables/PERRP.json`) are
identical: codes 40 to 59. Code 40 or 41 is the reference person (with or
without relatives), 42 and 45 an opposite-sex or same-sex spouse, and 43, 44,
46 and 47 an opposite-sex or same-sex unmarried partner (with or without
relatives). The rest are children, other relatives, housemates, roomers and
other nonrelatives. The restored domain is 40 to 59.

Observed directly in the pinned Census person members (rows; weighted share uses
`MARSUPWT`; production joins the restored column onto the ASEC H5 by exact
`PERIDNUM` join):

| income year | member | persons | partners 43 / 44 / 46 / 47 | partner rows | weighted share | reference persons (40-41) |
|---|---|---:|---|---:|---:|---:|
| 2022 | `pppub23.csv` | 146,133 | 1,058 / 2,628 / 19 / 184 | 3,889 | 2.80% | 56,839 |
| 2023 | `pppub24.csv` | 144,265 | 1,096 / 2,597 / 11 / 189 | 3,893 | 2.86% | 56,251 |
| 2024 | `pppub25.csv` | 142,125 | 1,095 / 2,464 / 13 / 179 | 3,751 | 2.75% | 55,762 |
| 2025 | `pppub26.csv` | 134,729 | 906 / 2,307 / 12 / 136 | 3,361 | 2.64% | 53,344 |

In every member `PERRP` has no missing values, codes 40 and 41 fall on
exactly the `P_SEQ == 1` rows, and no household has more than one partner.
The stage refuses a frame where any of that does not hold, and it refuses a
frame without `PERRP` rather than reading the absence as "no partner". Its
gate keeps the weighted partner share between 1% and 5%.

`A_EXPRRP` is not a substitute. Its code 13 holds partners and housemates
without relatives (`PERRP` 44, 47 and 55), and its code 12 holds partners with
relatives together with other nonrelatives with relatives (`PERRP` 43, 46, 54,
56 and 58).

ACS rows in the national multispine pool never reach this stage. They map
PUMS `RELSHIPP` 22 and 24 (opposite-sex and same-sex unmarried partner) to the
flag natively, as they map `RELSHIPP` 20 to `is_household_head`.

A frame built before this change lacks `PERRP`, with three distinct outcomes:

- **Raw stage and `--base-h5` inputs fail closed.** The schema-v4 raw loader rejects the old `asec_raw_stage` pin (which the US spec has pinned since 2026-08-17) and any pre-#38 raw checkpoint lacking `PERRP`. Any `--base-h5` base exported before #38 is likewise refused: the PUF support-base builder reruns `relationship_inputs` on it and fails, and the national release refuses it either in the stage (generic base) or in `us_relationship_inputs_signal_gate` (stacked-pool base, including the release's default published national build).
- **Resumed multispine pool checkpoints recompute stale stages.** When `build_us_multispine_pool` resumes from an `assembled`, `transferred` or `simulated` checkpoint that already carries `is_household_head` without `is_unmarried_partner_of_household_head`, it ignores the stale checkpoint and recomputes those stages rather than reusing it (pre-operator `assembled` checkpoints remain valid).
- **ACS local simulations withhold the missing input at `False`.** The ACS local lane loads its donor base without rerunning `relationship_inputs`. When that base lacks `is_unmarried_partner_of_household_head`, staging leaves the flag off both spines (`withheld_native_inputs` in `us_source_coverage.json` and `reviewed_limitations`) so ACS local simulations use `False` for the missing `is_unmarried_partner_of_household_head` input when calculating `spm_unit_head_spouse_earned_cap`. A fresh base built from the pinned inputs and Census members, as Route A builds for each commit, carries the flag.

## Columns added for survivor income and outside help

Added 2026-12-25. The CPS asks every person 15 and over about income after a
death and about money from people outside the household. No pinned input
carries either answer, the 2025 file included, so the restoration appends six
columns for every pooled vintage. `us_runtime/survivor_income.py` reads them.

| column | restored | what the build does with it |
|---|---|---|
| `FIN_VAL` | yes | `financial_assistance`, on every survey-based record |
| `SRVS_VAL` | yes | the total that a person's two sources are held to |
| `SUR_SC1`, `SUR_SC2` | yes | what each source is (below) |
| `SUR_VAL1`, `SUR_VAL2` | yes | the amount of each source |

The Census API codebooks for survey years 2024, 2025 and 2026
(`api.census.gov/data/<year>/cps/asec/mar/variables/<column>.json`) list the
same eleven codes for both source columns.
`tests/fixtures/us_cps_survivor_codebooks.json` keeps the eighteen answers with
their hashes, and a test holds the build's list to them.

| code | Census label | where the money goes |
|---|---|---|
| 0 | none or niu | nowhere |
| 1 | company or union survivor pension | private pension |
| 2 | Federal Government | public pension, and its federal part |
| 3 | US Military Retirement survivor pension | public pension |
| 4 | state or local gov't survivor pension | public pension |
| 5 | US Railroad Retirement survivor pension | public pension |
| 6 | worker compensation survivor | `survivor_benefits` |
| 7 | black lung | `survivor_benefits` |
| 8 | Regular payments from estates or trusts | `estate_income` |
| 9 | regular payments from annuities or paid-up life insurance | private pension |
| 10 | Other or don't know | `survivor_benefits` |

**Two halves.** The `eligibility_inputs` stage writes `financial_assistance` and
`survivor_benefits` before the support clone, so a record's tax-file copy
inherits both. The pensions and estate income go to the survey half alone,
after the copies are final (`with_us_survivor_income_by_source`). No line of a
copy changes. The filers' pension and estate lines there are amounts from tax
returns, which hold a survivor's pension already. Pensions are split into their
taxable and tax-exempt leaves by the same fixed share as every other CPS pension.
Nothing is drawn.

One limit remains. A dependent on a copy keeps the pensions of their own survey
record, not a tax return's, and holds no estate income
(`PUF_TAX_DETAIL_SURVEY_HELD_PERSON_OUTPUTS` in `puf_support.py`). So a
dependent's survivor pension or estate payment is on the survey half and in no
line of the copy.

**Sums of money income.** The steps that add up a household's money income count
both inputs: the SNAP fill's income ratio, the household income behind the
education-debt draw, and the county surface's income approximation. A file built
before the change keeps the sums it had.

**Answers that don't fit.** The parts always add up to `SRVS_VAL`:

- an amount without a code counts as code 10;
- a code without an amount adds nothing;
- if the two amounts add up to less than `SRVS_VAL`, the rest counts as code 10;
- if they add up to more, both are scaled down to it.

The base summary's `survivor_income_by_source` counts the people each rule
meets.

**Dollar year.** Each amount stays in the dollars of the record's own income
year, like every other CPS income in the pooled tables
([`us-asec-source-pins.md`](us-asec-source-pins.md), "Money"). A restatement of
survey incomes to the target year has to name `FIN_VAL`, `SRVS_VAL`, `SUR_VAL1`
and `SUR_VAL2`, or the inputs and lines they fill.

**Against Census's total.** The input-coverage check puts the file's outside
help, at the final weights, beside the total that Census's table PINC-08
publishes for 2024. The release tool writes it to `input_coverage.json` under
`reported_only`. It has no limit and stops nothing, and no calibration target
reads the input.

**Files built before.** A file from before this change carries neither input
and none of the six columns. Nothing refuses it for that:

- the eligibility stage and the survey-half step leave it as it is, and their
  gate asks for neither input;
- the SNAP fill reads it without the pair, and refuses a file with one of the two;
- the release's input-coverage and eCPS-parity checks grade it without the two
  inputs and record the reason. A file with either input, or any of the six
  columns, must carry both inputs with signal. A frame that the eligibility
  stage never ran on (it has no `veterans_benefits`) is incomplete, not older,
  and gets no such allowance;
- the L0 export's list of required columns doesn't name them.

The raw-stage checkpoint is not such a file. It is a base build's own
intermediate, and a base resumed from an old one would lack both inputs, so its
schema version moves to 7 and an older one is refused.

**ACS rows.** The ACS asks neither item on its own. `OIP` includes money from
people outside the household, and `RETP` includes survivor income, each inside
a combined amount. The state file's ACS rows therefore take 0 for both inputs
once its base carries them, and need an entry in
`acs_local_reviewed_fill_consumers.yaml`. To carry them there, the local income
pass has to draw both from the survey half with its other transfers, and the
amounts already drawn from `OIP` and `RETP` have to leave room for them.

**The multispine pool.** `multispine_pool.py` runs the eligibility stage on its
CPS rows and keeps only the outputs it declares for that stage, which it also
transfers to its ACS rows. The two inputs aren't among them, because a transfer
would draw them. A pool built since this change therefore carries the six
columns and neither input, and the release's checks refuse it, as they do today
for its missing SPM role and employer premium. Bringing the pool back needs the
same decision for its ACS rows as the state file's repair.
