# Build brief: who receives unemployment benefit in the Belgian model

For PolicyEngine/microcosm. This file stands alone; read `docs/agent-guide.md` in the repository first. Code names were checked at `bbeae4aa9` (main), `adceb260b` (#2337, donor profile version 4) and `8904cf359` (#2349, three shared kernels).

Short paths: `B/` is `packages/microcosm-build/src/microcosm/build/`. `T/` is `packages/microcosm-build/tests/engine_free/shared/`. BUILDER is `tools/build_be_transport_graph.py`. GEN is `tools/generate_be_target_references.py`.

## 1. What the step does, and why

1. It writes one true-or-false column per person, `receives_unemployment_benefit`: paid full unemployment benefit, or an exemption benefit, for an average month of 2025.
2. ONEM, Belgium's unemployment office, counts 326,794 payments in an average month of 2025: 288,077 to registered jobseekers, 7,248 to people not registered as jobseekers and 31,469 to people with an exemption, such as for training or study.
3. Belgian counts say how many: a rate for each region and sex for jobseekers, and one national rate for the other 38,717.
4. Survey answers about work say who can be chosen, and a keyed random number decides among them. No US benefit record and no money amount is read.
5. The steps run in this order: jobs, pensions, unemployment, calibration. Nobody with a Belgian job or a Belgian legal pension is chosen.
6. Calibration then fits one new row, the national 326,794. **Hitting it proves nothing about the rule**, because the draw aims at it. The tests are age, living alone and the regions after calibration. A report script prints them.

**What the column isn't.** ONEM's payments stand in for people. It is an average month, not everybody paid at some time in the year. It leaves out temporary unemployment, the top-up for part-time workers and career breaks. It carries no amount.

## 2. Where to start

- Start from the branch `be-jobs`: `git fetch origin be-jobs`, then `git switch -c be-unemployment-step origin/be-jobs`. If `be-jobs` is already merged, start from `main`.
- **If neither has `has_belgian_job` in BUILDER, stop and say so.** Don't build the jobs step yourself.
- The base must already hold #2337 and #2349. `git grep -n "labour_force_status" -- packages/microcosm-frame/src/microcosm/frame/concepts.py` and `git grep -n "takeup.assign_ordered@1" -- packages/microcosm-build/src` must both print lines. If #2349 has moved past the commit above, use the version on your base.
- From the jobs step you need its flag, `has_belgian_job` (person, bool, on `be.central`), its switch `jobs_step_released`, its stream constant `JOB_STREAM`, and `jobs_on_documents()` in `test_support/microcosm_build/be_jobs_on.py`. If the branch gave one of them another name, use that name.
- Look for `receives_legal_pension` in BUILDER too. Section 6.2 says what changes if your base has the pension step.
- Write down the base commit (`BASE` below) and run the tests of section 9 on it before you change anything. If you later merge a newer `be-jobs` or `main`, that merge commit is the new `BASE`.
- Push early and open a draft pull request to `main`, because CI runs only there. Its first lines must say that it contains `be-jobs` and must merge after it, and that the step is off.
- **ONEM's 2025 facts are merged in PolicyEngine/chronicle but aren't in Belgium's pinned facts file** (`B/be/chronicle_feed.json`). So the step ships switched off and is tested on made-up facts.

## 3. The whole change, in the order to build it

1. GEN: the new rows, the national target row, the two ONEM areas, and the operation inside `selector_digest` (section 5).
2. `B/be/reference_inventory.json`: 31 digests. `packages/microcosm-build/tests/fixtures/be_decided_rows.json`: 7 digests (section 5.6).
3. BUILDER: the switch, five nodes, one more input for `be.targets.problem`, and the checks (sections 6 and 7).
4. New: `tools/report_be_unemployment.py`, the report and its marks (section 10).
5. New: `test_support/microcosm_build/be_unemployment_on.py`, `T/test_be_unemployment.py` and `T/test_be_unemployment_report.py` (sections 8 and 10).
6. The guard changes in `T/test_be_target_references.py` and `T/test_be_transport_graph.py` (section 7).
7. `packages/microcosm-build/tests/golden/be_country_spec.json`: the hash of `reference_inventory.json` and the fingerprint.
8. `changelog.d/be-unemployment-receipt.added.md`: one entry.

**No Python file under `packages/*/src` changes.** `B/be/transport_graph.json`, `precal_references.json`, `target_references.json`, `calibration_bindings.json`, `scenarios.json`, `receipt_contract.json`, `reference_selection.json` and `donor_profile.json` stay byte for byte as the jobs branch left them.

## 4. The rule

### Who can be chosen

Everybody gets a code in `unemployment_pool_group`:

| Code | Name | Test |
|---|---|---|
| 1 | Worked and looked | Usual hours above 0 and weeks looking above 0 |
| 2 | No work, 25 or over | Usual hours 0, aged 25 or over, and not `retired` at the interview |
| 3 | No work, under 25 | Usual hours 0, aged under 25, and `unemployed` at the interview |
| 4 | Barred | Everybody else |

Codes 1 to 3 also need all of these: aged 18 to 64, not a full-time student, no Belgian job and, once the pension step is on, no Belgian legal pension.

`weeks_looking_for_work` and `labour_force_status` come from donor profile version 4.

- `weeks_looking_for_work` 0 means "none" or "not asked", because the survey asks only people who worked part of the year. So code 1 finds recent job losers.
- Under 25 needs a search at the interview, because a young Belgian without work history is paid only after a waiting period as a registered jobseeker.
- Full-time students are left out on purpose, although ONEM pays exemptions for study. The model can't tell an exempted jobseeker from another student. The rows' note says so (section 5.2).
- **A known weakness:** code 2 keeps people whose interview status is `other_inactive` or `disabled`, so many of them show no sign of looking for work. The report counts them by status.

### How many

`takeup.assign_ordered@1` takes a rate for each cell, multiplies it by the weighted people in the cell, **barred people included**, and stops the build if the people who aren't barred weigh less than that. So each cell and its rate cover everybody aged 18 to 64.

| Cell | Jobseekers (ONEM) | People 18 to 64 (Statbel) | Rate |
|---|---:|---:|---:|
| Brussels, men | 35,310.15 | 409,193 | 8.63% |
| Brussels, women | 25,992.85 | 412,811 | 6.30% |
| Flanders, men | 61,007.73 | 2,042,553 | 2.99% |
| Flanders, women | 44,909.60 | 2,014,794 | 2.23% |
| Wallonia, men | 69,612.83 | 1,111,407 | 6.26% |
| Wallonia, women | 51,244.08 | 1,108,708 | 4.62% |
| **Others, national** | 38,717 | 7,099,466 | 0.545% |

- ONEM publishes no table by region and sex. Each region's payments are split by the national share of men (151,597.83 of 263,193.50) and women (111,595.67). One split for all regions is an assumption. The sex table covers 263,193.50 of the 288,077.25 jobseekers.
- **ONEM's Wallonia leaves out the German-speaking Community.** The model's `BE3` holds both. So the Walloon cells add ONEM's two areas: 119,536.08 and 1,320.83. Never compare ONEM's Wallonia row alone with `BE3`.
- The German-speaking Community has no cell of its own, because the pinned facts hold no population there by age and sex. It gets the Walloon rate, which is about twice what ONEM's own count implies there (an estimate). So the model will put too many jobseekers there: a known weakness.
- The 38,717 others follow the people left in the pool, not ONEM's regions, so too many may land in Flanders: another known weakness.
- Rates and not counts, because calibration then moves each cell's population to Statbel's, and the recipients move with it.

### Who, inside a cell

The kernel's `"mode": "control"` ignores the classes and keeps barred people out. Its receipt still splits each cell by code. **Don't write `"ordered"`:** that would take all of code 1 first, which is another rule.

### What this step doesn't need

Build no new version of `receipt_contract.json`, no knob in `scenarios.json`, no made-up payment, no area-by-sex indicator in `calibration_bindings.json`, and don't use `takeup.assign@1`. The ordered kernel does the work of all of them.

## 5. The rows (GEN)

### 5.1 New rows in `precal_references.json`

Twenty-one rows, made only when the facts are there. `_rate_row` below gives their common fields. They have period 2025, no filter and no tolerance.

| Rows | Name | Operation |
|---:|---|---|
| 8 | `onem_jobseekers_by_area_sex__{area}__{sex}`, areas `brussels`, `flanders`, `wallonia_excl_dg`, `german_speaking_community` | `scaled_by_ratio`: the area's jobseekers × one sex ÷ both sexes |
| 1 | `onem_other_payments` | `sum` of `non_jobseeker` and `specific_exemption` |
| 6 | `statbel_people_18_64_for_jobseekers__{be1,be2,be3}__{sex}` | `linear_combination` of one fact. Weight 1, but **0.5 for `be3`** |
| 6 | `statbel_people_18_64_for_other_payments__{be1,be2,be3}__{sex}` | `linear_combination` of one fact, **weight 6** |

**Why the weights.** The kernel divides the *mean* of a cell's numerator rows by the *mean* of its denominator rows. We want sum over sum. So a population row's weight is the number of denominator rows ÷ the number of numerator rows in its cell: 1 ÷ 1 for Brussels and Flanders, 1 ÷ 2 for Wallonia, 6 ÷ 1 for the national cell. Shared code doesn't notice a wrong weight.

**Why the shapes.** Existing guards decide them:

- The compiler refuses a base made of facts from two places (`_calibration_hierarchy` in `B/ledger_targets.py`). So Wallonia is two rows and not one sum.
- `_unpinned` in `T/test_be_target_references.py` wants every operand to be one fact with its key. So no operand lists several facts.
- `_read_violations` and `_separation_violations` in the same file refuse a base fact that calibration and pre-calibration share. The 18 calibration targets already read these Statbel facts as their base, so an `identity` row on them is refused. A `linear_combination` has no base and may read them.
- The measure is `people` and not a flag, because `_fitted_diagnostic_columns` refuses an active input row that shares a measure with a later diagnostic.

### 5.2 The generator code

Add beside the other constants. The helpers it calls exist. `ruff format` will lay the code of this brief out again.

```python
UNEMPLOYMENT_USE = "unemployment_receipt_rate"
# Parked until the switch-on change sets it to "active" (section 11).
UNEMPLOYMENT_STATUS = "requires_unemployment_step"
UNEMPLOYMENT_DECISION = SESSION_DECISION
UNEMPLOYMENT_REASON = (
    "The unemployment step reads this row before calibration. It runs only when all "
    "its rows are active, ONEM's 2025 target is active and the jobs step is on."
)
UNEMPLOYMENT_NOTE = (
    "The unemployment step reads this row before calibration. ONEM counts payments, "
    "and they stand in for people. Full-time students are left out on purpose, "
    "although ONEM pays exemptions for study: the model can't tell an exempted "
    "jobseeker from another student."
)
UNEMPLOYMENT_TARGET_NOTE = (
    "ONEM counts payments, and they stand in for people. The draw before calibration "
    "aims at the same count, so a good fit is no evidence for the rule."
)
_ONEM = "onem_rva."
_JOB_SEARCH = "onem_rva.job_search_status"
# ONEM prints the German-speaking Community apart from Wallonia, and Chronicle gives
# each its own scope: area slug -> model region, geography level, id and vintage.
ONEM_AREAS = {
    "brussels": ("be1", "nuts1", "BE1", "NUTS_2024"),
    "flanders": ("be2", "nuts1", "BE2", "NUTS_2024"),
    "wallonia_excl_dg": (
        "be3", "statistical_scope",
        "onem_rva:wallonia_excluding_german_speaking_community", "current",
    ),
    "german_speaking_community": (
        "be3", "statistical_scope",
        "ostbelgien:deutschsprachige_gemeinschaft", "nis_2025",
    ),
}
ONEM_SCOPES = {
    (area, vintage)
    for _, level, area, vintage in ONEM_AREAS.values()
    if level == "statistical_scope"
}
ONEM_RECORD_SETS = {
    "total": f"{_ONEM}unemployment.cy{POLICY_YEAR}.complete_unemployment.country",
    "parts": f"{_ONEM}unemployment.cy{POLICY_YEAR}.complete_unemployment.parts.country",
    **{s: f"{_ONEM}unemployment_region_status.cy{POLICY_YEAR}.{s}" for s in ONEM_AREAS},
    **{
        sex: f"{_ONEM}unemployment_sex_household.cy{POLICY_YEAR}.{sex}.country"
        for sex in ("male", "female", "all")
    },
}


def onem_facts(inventory):
    """ONEM's 2025 facts for the step, or None without any. Some of them: an error."""
    if not any(inventory.cells(name) for name in ONEM_RECORD_SETS.values()):
        return None
    jobseeker = {_JOB_SEARCH: "jobseeker"}
    in_table = {**jobseeker, "onem_rva.admission_basis": "work_sex_household_table"}

    def read(name, dimensions):
        return inventory.one(ONEM_RECORD_SETS[name], dimensions=dimensions)

    facts = {
        "total": read("total", {}),
        "others": [
            read("parts", {_JOB_SEARCH: part})
            for part in ("non_jobseeker", "specific_exemption")
        ],
        "areas": {slug: read(slug, jobseeker) for slug in ONEM_AREAS},
        "sexes": {sex: read(sex, {**in_table, "person.sex": sex}) for sex in SEXES},
        "both_sexes": read("all", in_table),
    }
    for slug, (_, level, area, vintage) in ONEM_AREAS.items():
        place = facts["areas"][slug]["geography"]
        if (place["level"], place["id"], place["vintage"]) != (level, area, vintage):
            raise ValueError(f"ONEM's area {slug} has another geography: {place}.")
    return facts
```

`inventory.one(..., dimensions=...)` compares the whole set of dimensions. So `{job_search_status: jobseeker}` finds the `all_statuses` row, which alone has no status dimension. In the sex table the row without a household category is the total.

Then write `unemployment_references(inventory)`. It returns `([], {})` when `onem_facts` gives `None`, and otherwise the 21 rows, in the order of the table above, and a label for each of the four contracts. A label names the office, what is counted and the period.

```python
def _rate_row(fact, *, name, contract, category, extra=None):
    parked = UNEMPLOYMENT_STATUS != "active"
    row = _reference(
        fact, name=name, contract=contract, category=category, entity="person",
        measure="people", measure_kind="prepared_column", family="unemployment_receipt",
        reference_set="precal", status=UNEMPLOYMENT_STATUS, method_card="BE-MC6",
        method_card_status=UNEMPLOYMENT_DECISION,
        reason=UNEMPLOYMENT_REASON if parked else None,
        note=None if parked else UNEMPLOYMENT_NOTE,
    )
    row["period_match_policy"] = "exact"
    row["metadata"].update(precal_use=UNEMPLOYMENT_USE, **(extra or {}))
    return row


def _people_18_64(inventory, region, sex, weight, use):
    fact = inventory.one(
        STATBEL_POPULATION.format(year=POLICY_YEAR), geography=region,
        dimensions={"person.age_band": "18_64", "person.sex": sex},
    )
    contract = f"statbel_people_18_64_for_{use}"
    row = _rate_row(
        fact, name=f"{contract}__{region.lower()}__{sex}", contract=contract,
        category="statbel.demography",
        extra={"ageing": f"none: 1 January {POLICY_YEAR} resident population"},
    )
    shared = row["ledger_selector"]
    pins, key = shared.pop("dimension_values"), shared.pop("aggregate_fact_key")
    operand = {
        "weight": weight, "label": f"{region} {sex} 18 to 64",
        "dimension_values": pins, "aggregate_fact_key": key,
    }
    _combine(row, shared, [operand])
    return row
```

- **Jobseeker row:** `_rate_row(area_fact, …, contract="onem_jobseekers_by_area_sex", category="onem.caseloads")`, then `value_operation` `"scaled_by_ratio"` and `value_operands` `[{"role": "base"}, _operand("numerator", sexes[sex]), _operand("denominator", both_sexes)]`. The base operand takes no other key: `reviewed_reads` in BUILDER refuses it.
- **Others row:** `_rate_row(others[0], …, contract="onem_other_payments", category="onem.caseloads")`, then `ledger_selector` `_member_selector(others)`, `value_operation` `"sum"` and `expected_member_count` 2.
- **Weights:** compute them, don't type them: `_number(Fraction(denominators, numerators))` for the cell gives 1, 0.5 and 6.
- Every ONEM row's `ageing` text is `"none: average of the twelve months of 2025"`.

### 5.3 The national target row

`calibration_references` builds one parked ONEM row today, `onem_complete_unemployment_recipients`, from the 2024 fact. Move that into its own function, `unemployment_target(inventory)`, which returns the row and its label, so that a test can call it without the feed. **Today's lookup by specification id (`inventory.one(spec=…)`) will find two facts once 2025 is in the file, and stop**, because both years use the same id. So:

- If `onem_facts(inventory)` is `None`, read the 2024 fact by its record set, `onem_rva.unemployment.cy2024.complete_unemployment.country`, and build today's row unchanged, byte for byte.
- Otherwise build the row, under the same name and contract, from the 2025 total: `status=UNEMPLOYMENT_STATUS`, `method_card_status=UNEMPLOYMENT_DECISION`, `tolerance="0.05"`, `measure="receives_unemployment_benefit"`, `measure_kind="receipt_flag"`, `reason=UNEMPLOYMENT_REASON` while parked, `note=UNEMPLOYMENT_TARGET_NOTE` once active, `period_match_policy` `"exact"`, and the `ageing` text of the other ONEM rows. The 2024 row then goes.
- The label is `"ONEM/RVA complete-unemployment payments, 2025 monthly average"`.

### 5.4 Three helpers

**`_belgian`.** Admit ONEM's two scopes and nothing else: `level == "statistical_scope" and (area, geography.get("vintage")) in ONEM_SCOPES`.

**`_vintage_authority`.** Return `None` for `statistical_scope`, as for `country`. `_belgian` has already checked the vintage. Don't add the level to `GEOGRAPHY_VINTAGES`, because the inventory publishes that table.

**`selector_digest`.** Add `"value_operation"` to the two keys it digests, so that a row can't change from `sum` to `scaled_by_ratio` without a new review. If your base already does this, skip it and its digest edits.

### 5.5 Where it plugs in

Put the wiring in one small function, `add_unemployment_references(precal, labels, description, operations, inventory)`, so that a test can reach it without the feed. `build_reference_documents` calls it once, after the pension rows and the jobs rows.

- Without rows it returns its four arguments as they came.
- With rows it adds them at the end, merges the labels, and adds `"scaled_by_ratio"` and `"linear_combination"` to the operations where they are missing.
- In the description it replaces "Identity and sums only; no observation is carried." with "No observation is carried." and one sentence: 21 rows give the unemployment step its rates, ONEM's payments over Statbel's residents. It raises if that text isn't there.

### 5.6 New digests without the facts file

GEN needs the pinned Chronicle artifact, which you don't have. You don't need it: `selector_digest` is a pure function of a committed row.

- Write a throwaway script and don't commit it. For each entry of `resolved_reads` in `reference_inventory.json` that isn't a `factor:` entry, find the committed row by name and set `selector_sha256` to `generator.selector_digest(row)`. Write the file with GEN's own `_encode`.
- **Exactly 31 entries must change:** 18 rolled targets, 5 pay rows, 6 rolled holdouts and 2 combined diagnostics. More rows may have an operation if the jobs branch added some. Count them first, and compare.
- Do the same in `be_decided_rows.json`. **Exactly 7 entries must change:** the 5 pay rows, `rsz_people_with_pay` and `rsz_pay`. Say in the pull request that these are new digests of the same reviewed rows.

## 6. The nodes (BUILDER)

### 6.1 The switch

`unemployment_step_released(precal, targets, selection)` follows `pay_step_released`. The rows are the switch.

It reads the rows whose `metadata.precal_use` is `unemployment_receipt_rate`, and the target row.

- **No such pre-calibration row:** off. The target row must then not be active.
- **All 21 parked and exempt in `reference_selection.json`, the target row parked and exempt:** off.
- **All 21 active and none exempt, the target row active for 2025 and not exempt:** on.
- **Anything else:** `ValueError`, also a row without a stated `activation_status`.

`documents()` calls it after the jobs switch. It raises if the step is on while the jobs step is off, or while the `choices` of `donor_profile.json` lack `"weeks_looking_not_asked": "read_zero"`. Test the choice, not the version number.

### 6.2 Five nodes

They run on `be.central`, in this order, after the last jobs node and the last pension node, and before `*calibration_nodes(...)`. `unemployment_nodes(released, pensions=False)` returns `[]` when the step is off.

| Node | Kernel | Reads (person) | Writes (person) |
|---|---|---|---|
| `be.unemployment.pool` | `transport.group_columns@1` | `age`, `enrolled_full_time`, `has_belgian_job`, `labour_force_status`, `usual_weekly_hours`, `weeks_looking_for_work` | `unemployment_pool_group` int64 |
| `be.unemployment.jobseekers` | `takeup.assign_ordered@1` | `age`, `region_nuts1`, `sex`, `take_up_seed`, `unemployment_pool_group` | `receives_unemployment_benefit_as_jobseeker` bool, `unemployment_jobseeker_class` int64 |
| `be.unemployment.rest` | `transport.group_columns@1` | `receives_unemployment_benefit_as_jobseeker`, `unemployment_pool_group` | `unemployment_rest_group` int64 |
| `be.unemployment.others` | `takeup.assign_ordered@1` | `age`, `take_up_seed`, `unemployment_rest_group` | `receives_unemployment_benefit_other` bool, `unemployment_other_class` int64 |
| `be.unemployment.receives` | `transport.group_columns@1` | the two flags | `receives_unemployment_benefit` bool |

- The two `takeup.assign_ordered@1` nodes also take the artifact `surface` from `be.facts.precal`. They must own both the `flag` and the `class` column. Don't ask for the optional `draw`.
- Make the other three with `person_columns_node`, which also reads household `source_household_id`. The jobs branch should have given it a keyword `population`. If not, add `population=FAMILY_BENEFITS`, so that today's callers get the same node. Pass `"be.central"` here.
- **Pensioners.** Belgium doesn't pay both benefits to one person. The pension step writes `receives_legal_pension` (person, bool) on `be.central`. With `pensions=True` the pool also reads that column and bars those people. If your base has the pension step, `documents()` passes that step's receipt switch, and otherwise `False`. Rule 7 in section 7 then refuses a later graph that has pensioners and doesn't bar them. If the pension step lists the nodes that may read its columns, add the pool.

```python
UNEMPLOYMENT_AGES = (18, 64)
IN_POOL, BARRED_FROM_POOL = (1, 2, 3), 4


def unemployment_pool_expression(pensions=False):
    age, status = ["column", "age"], ["column", "labour_force_status"]
    hours, weeks = ["column", "usual_weekly_hours"], ["column", "weeks_looking_for_work"]
    first, last = UNEMPLOYMENT_AGES
    may_be_chosen = [
        "and",
        ["ge", age, first],
        ["le", age, last],
        ["eq", ["column", "enrolled_full_time"], False],
        ["eq", ["column", "has_belgian_job"], False],
    ]
    if pensions:
        may_be_chosen.append(["eq", ["column", "receives_legal_pension"], False])
    no_work, adult = ["eq", hours, 0], ["ge", age, 25]
    # The kernel has no "not".
    not_retired = ["where", ["eq", status, "retired"], False, True]
    not_adult = ["where", adult, False, True]
    groups = (
        ["and", may_be_chosen, ["gt", hours, 0], ["gt", weeks, 0]],
        ["and", may_be_chosen, no_work, adult, not_retired],
        ["and", may_be_chosen, no_work, not_adult, ["eq", status, "unemployed"]],
    )
    expression = BARRED_FROM_POOL
    for code, test in reversed(list(zip(IN_POOL, groups, strict=True))):
        expression = ["where", test, code, expression]
    return expression
```

`be.unemployment.rest` is `["where", ["column", "receives_unemployment_benefit_as_jobseeker"], 4, ["column", "unemployment_pool_group"]]`. `be.unemployment.receives` is `["or", …]` of the two flags.

### 6.3 The two assignments

Each goes in as `assignment`, canonical JSON text, with `assignment_sha256`, the SHA-256 of that text. `integer_sum_node` shows the pattern.

```python
def unemployment_assignment(program):
    ages = [
        predicate("age", "ge", UNEMPLOYMENT_AGES[0]),
        predicate("age", "lt", UNEMPLOYMENT_AGES[1] + 1),
    ]
    domains = {"age": {"kind": "nonnegative_integer"}}
    pairs = [(region, sex) for region in REGIONS for sex in SEXES]
    people = {
        (region, sex): f"statbel_people_18_64_for_{program}__{region.lower()}__{sex}"
        for region, sex in pairs
    }
    if program == "jobseekers":
        domains |= {
            "region_nuts1": {"values": list(REGIONS)}, "sex": {"values": list(SEXES)}
        }
        cells = [
            {
                "name": f"{region.lower()}_{sex}",
                "predicates": [
                    predicate("region_nuts1", "eq", region),
                    predicate("sex", "eq", sex),
                    *ages,
                ],
                "numerator": [
                    f"onem_jobseekers_by_area_sex__{area}__{sex}"
                    for area, (model_region, *_) in ONEM_AREAS.items()
                    if model_region == region.lower()
                ],
                "denominator": [people[region, sex]],
            }
            for region, sex in pairs
        ]
        group, flag, chosen_class = (
            "unemployment_pool_group", "receives_unemployment_benefit_as_jobseeker",
            "unemployment_jobseeker_class",
        )
    else:
        cells = [
            {
                "name": "be", "predicates": ages, "numerator": ["onem_other_payments"],
                "denominator": list(people.values()),
            }
        ]
        group, flag, chosen_class = (
            "unemployment_rest_group", "receives_unemployment_benefit_other",
            "unemployment_other_class",
        )
    return {
        "seed_column": "take_up_seed", "seed": 0,
        "stream": f"be:unemployment:{program}:v0",
        "class_column": group, "classes": list(IN_POOL),
        "barred_class": BARRED_FROM_POOL,
        "input_domains": domains, "eligible": ages, "cells": cells,
        # Everybody in the pool has the same chance. "ordered" is another rule.
        "mode": "control",
        "outputs": {"flag": flag, "class": chosen_class},
    }
```

`program` is `"jobseekers"` or `"other_payments"`. Refuse any other text. Import `ONEM_AREAS` and `SEXES` from GEN.

- **Streams.** The two draws and the jobs draw (`JOB_STREAM`, `be:jobs:v0`) must have three different stream names. With one stream for two draws, each person gets the same number twice, and shared code doesn't notice. Copies of one surveyed person share a `take_up_seed`, and so a number.

### 6.4 Calibration

`calibration_nodes(unemployment=False)`: when the step is on, add `receives_unemployment_benefit` to the person columns of `be.targets.problem`. Nothing else in that function changes. `test_the_builder_refuses_diagnostic_rows_before_calibration` replaces the function with one that takes no argument: make it `lambda **options: [*made(**options), reader]`.

**Don't add the flag to `calibration_bindings.json`.** `be.targets.prepare` must own every column that file declares and must find every required input, and it doesn't write this one.

### 6.5 Text in the graph

When the step is on, add one line to `pending_outputs`: `"Unemployment benefit is a true-or-false column for an average month of 2025. It has no amount, and the export leaves it out."` When it is off, add nothing, so that the packaged graph doesn't change.

## 7. Guards: what changes, and what keeps each one strict

| Guard | Change | Kept strict by |
|---|---|---|
| `INVENTORIED_OPERATIONS` in BUILDER | Add `"scaled_by_ratio"`. The inventory lists its base, numerator and denominator facts | `test_reads_the_inventory_leaves_out_are_refused`, rewritten (below) |
| `selector_digest` in GEN | Now covers the operation | The first part of the same test |
| `_belgian`, `_vintage_authority` in GEN | Two ONEM scopes | `test_belgian_selectors_never_name_german_or_french_rows`, extended: another `onem_rva:` scope, a right scope with a wrong vintage, and `eurostat:ert_bil_eur_a:USD` are all refused |
| `BELGIAN_LEVELS`, `_vintage_violations` in `T/test_be_target_references.py` | Know the two scopes, typed by hand. A scope row carries its own vintage and no layer authority | The same test, and `test_vintage_mutants_refuse` with one scope case |
| `_weight_violations` in the same file | Reads a second hand-written table, `RATE_WEIGHTS`, for the 12 population rows | A changed weight on a `be3` row and on a national row are both reported |
| The switch | New, section 6.1 | `test_the_switch_takes_all_or_nothing` |
| `check_unemployment_nodes(graph, released)` in BUILDER | New, called from `documents()`, see below | `test_the_graph_holds_the_five_nodes_or_none` |

- **`test_reads_the_inventory_leaves_out_are_refused` must not lose a case.** It fails once `scaled_by_ratio` is known. Rewrite it in two parts. First, changing only `value_operation` on a reviewed row is refused, for `sum`, `scaled_by_ratio`, `rolled_forward_by_ratio` and `linear_combination`; the message is now "reads facts that reference_inventory.json doesn't list". Second, with the digest made again (`_reviewed_again`), an operation that isn't inventoried, such as `difference`, is still refused "because of its operation", and so is a `linear_combination` whose entry lists base facts. Keep the last case, on the base operand.
- **Don't put the 12 rows in `COMBINATIONS`.** `test_undecided_rows_say_who_decides_them` looks up every name in it among the packaged rows, and these rows aren't packaged yet.
- Don't change `_separation_violations`, `_unpinned`, `_miscounted`, `check_calibration_reads`, `check_comparison_ancestry` or `check_money_reads`. The new rows and nodes pass them as they are.

`check_unemployment_nodes` refuses a graph unless all of these hold:

1. The nodes whose id starts with `be.unemployment.` are exactly the five, in order, when the step is on, and none when it is off.
2. Each runs on `be.central`, and each is in `calibration_ancestors(graph)`.
3. Each reads exactly the columns in the table of section 6.2 and no other. With the pension step on, the pool also reads `receives_legal_pension`.
4. No other node writes a column that they write.
5. Only `be.targets.problem` reads one of those columns outside the five. The battery and the export don't.
6. No two draws share a stream, the jobs draw included. A pension draw counts too. If the jobs step's `check_jobs_nodes` already compares every draw, rely on it and keep only the test.
7. If any node on `be.central` writes `receives_legal_pension`, the pool reads it and runs after that node.

## 8. Tests

### 8.1 The made-up package

`be_unemployment_on.py` starts from `jobs_on_documents()` and adds the step. It writes no file.

- It builds made-up facts and calls GEN's own `add_unemployment_references` and `unemployment_target` on `generator.Inventory(facts)`. Then it sets each status to `active` in memory, with the note in place of the reason.
- It replaces the packaged target row and its inventory entry, and takes that row's exemption out of its copy of `reference_selection`.
- It adds an inventory entry for each new row with `generator._resolved_row`, and makes each changed document's `hierarchy` again with `generator._hierarchy(rows, labels)` over all rows. The old labels are in `hierarchy.target_labels`.

`_synthetic_fact` in `T/test_be_target_references.py` shows a minimal fact, and `be_statbel_nuts1_age_sex_population_2025.jsonl.gz` in the test fixtures holds real Statbel ones. Give each made-up fact a `semantic_fact_key` too, because `_resolved_row` needs one. The ONEM facts have source name `onem_rva_unemployment`, measure id `monthly_average_payments`, source concept `onem_rva.complete_unemployment.monthly_average_payments`, entity `person`, unit `count`, aggregation `sum`, period type `calendar_year`. The total has measure id `receives_unemployment_benefit` and source concept `onem_rva.complete_unemployment.monthly_average_recipients`. Every dimension and value needs a label, or the compiler refuses the row. Check all names against `packages/onem_rva/*/source_package.yaml` on PolicyEngine/chronicle's main branch. **If a name differs there, that file is right and this brief is wrong.**

The values:

| Made-up fact | Value |
|---|---:|
| Jobseekers: Brussels, Flanders, Wallonia without the German-speaking Community, German-speaking Community | 300, 500, 200, 40 |
| Sex table: men, women, both | 60, 40, 100 |
| Not registered; exemptions; the total | 30; 60; 1,130 |
| People 18 to 64, men then women: `BE1`, `BE2`, `BE3` | 2,000 and 2,400; 5,000 and 4,000; 1,200 and 1,600 |

They must give these rates:

| Cell | Rate | What a common mistake gives |
|---|---:|---|
| `be1_male`, `be1_female` | 9%, 5% | |
| `be2_male`, `be2_female` | 6%, 5% | |
| `be3_male`, `be3_female` | 12%, 6% | 6% and 3% with weight 1; 10% and 5% without the German-speaking area |
| `be` (others) | 90 ÷ 16,200 = 0.5556% | 3.33% with weight 1 |

### 8.2 `T/test_be_unemployment.py`

| Test | What it checks |
|---|---|
| `test_the_pool_table` | The people of the pool table below, with codes typed by hand. Catches a wrong age edge, and retired people, students, job holders or full-year workers let in |
| `test_the_rates_are_onem_over_statbel` | Compiles the made-up rows and compares the kernel's `cell_rate` with the table above. Catches wrong weights, a lost area and swapped sexes |
| `test_the_rows_name_the_right_onem_facts` | The record set, dimensions and area of each row, typed by hand. Catches spending, status or under-25 rows in place of the totals |
| `test_a_cell_takes_its_number` | The worked case below, through the first four real nodes. Also each cell's region, sex, ages and row names against a table typed by hand. Catches two cells with swapped regions, and a rate applied to the pool instead of the cell |
| `test_the_chance_is_equal` | In a large made-up cell the chosen shares of codes 1, 2 and 3 follow the pool's, and `"ordered"` gives another answer |
| `test_a_cell_that_runs_short_stops_the_build` | A pool below the number wanted raises and names the cell. Catches a spare rule |
| `test_nobody_has_two_flags` | The final flag is true exactly when one of the two is, never both, and never for a job holder. Each of the two is true for somebody. Make the pool so small that the test fails when the second draw reads `unemployment_pool_group` in place of `unemployment_rest_group` |
| `test_a_pensioner_is_never_chosen` | With `pensions=True` and a made-up node that writes `receives_legal_pension`: a person of 62 with a pension and no job gets code 4. Without the column in the pool, the builder refuses the graph |
| `test_copies_share_their_number` | Shuffled rows, and other ids for the copies of one person, change nobody's draw |
| `test_money_changes_nothing` | Doubling every amount and flipping `has_disability` and `weeks_unemployed` leaves the three flags as they were |
| `test_the_graph_holds_the_five_nodes_or_none` | One failing case or more for each rule of `check_unemployment_nodes` (section 7) |
| `test_the_switch_takes_all_or_nothing` | Every state of section 6.1, and each way to be neither on nor off: 20 on, one parked, one exempt, a missing status, target off, target on alone, jobs off, the donor choice missing |
| `test_the_generator_makes_nothing_without_the_facts` | No ONEM 2025 fact: no rows, and today's 2024 target row. All facts, with the 2024 total still there: 21 rows and the 2025 target. All but one: an error |
| `test_the_generator_adds_the_rows_at_the_end` | `add_unemployment_references` with and without the facts. The source of `build_reference_documents` calls it once, and that of `calibration_references` calls `unemployment_target` once. Catches rows that are made and never written |
| `test_the_rule_never_reads_its_tests` | No rule row names a record set that contains `under_25`, `two_years_or_more`, `age_50_plus` or `region_household`. Those facts belong to the marks |
| `test_the_step_runs_before_the_fit` | All five nodes are in `calibration_ancestors`, after the jobs nodes, and `be.targets.problem` reads the flag |
| `test_the_graph_composes_with_the_step_on` | `compose_transport_graph` and `compile_graph` accept it. `test_composes_through_export_with_test_receipt` shows how. Its `create_outputs` also needs the interview columns of section 6.2 |
| `test_the_problem_measures_the_flag` | Runs `targets.compile@1` and `targets.problem@1` on made-up people: the row's estimate equals the weighted flags |
| `test_the_packaged_graph_is_unchanged` | With the step off, `documents()` gives the committed graph |
| `test_pay_runs_still_compose` | With the step on, `run_documents(name)` works for every run in `tools/be_pay_scenarios.json` |

**The pool table.** Everybody has no Belgian job, isn't a full-time student and has 0 weeks looking, unless stated.

| Usual hours | People and expected codes |
|---|---|
| 0, aged 40 | `retired` 4. `employed`, `unemployed`, `disabled`, `other_inactive` and `not_classified` 2 |
| 0, aged 24 | `unemployed` 3. The other five 4 |
| 0, `unemployed` | Aged 17 and 65: 4. Aged 18: 3 |
| 0, `other_inactive` | Aged 25 and 64: 2 |
| 20, aged 20 and aged 40 | 0 weeks: 4. 1 week: 1 |
| Codes 1, 2 and 3 above | The same people as full-time students, and with a Belgian job: 4 |

**The worked case.** Each of the six cells has 100 people aged 18 to 64 with weight 10, 40 of them in the pool, and also people of 17 and 65. Jobseekers chosen: 9, 5, 6, 5, 12 and 6, in the order of the rate table. Others chosen: 3, because 6,000 × 90 ÷ 16,200 = 33.3 and 30 is nearer than 40. Nobody of 17 or 65 is chosen.

**Test each new guard twice:** once by calling it, and once through `builder.documents()` with the step on. For the switch, serve 20 active rows. For the nodes, add a `be.unemployment.extra` node by replacing `calibration_nodes`, as `test_the_builder_refuses_diagnostic_rows_before_calibration` does.

Run every rate and pool test through the real kernels, `GROUP_COLUMNS` and `TAKEUP_ASSIGN_ORDERED`. `T/test_be_pay_map.py` shows how to call a kernel on a small table.

## 9. What must not move

New Zealand's, the UK's and the US's graphs, hashes and golden files. Show it:

- First prove that the command sees changes: `git diff --name-only origin/main $BASE -- ':(glob)packages/*/src/**'` must list #2337's and #2349's files, unless both are already on `main`. Without `:(glob)` git finds nothing, whatever you changed.
- Then `git diff --name-only $BASE...HEAD -- ':(glob)packages/*/src/**'` prints one line, `packages/microcosm-build/src/microcosm/build/be/reference_inventory.json`.
- `git diff --stat $BASE...HEAD -- packages/microcosm-build/tests/golden` names only `be_country_spec.json`, and in it only the hash of `reference_inventory.json` and the fingerprint. `test_country_spec.py` says how to make it again.
- `python -m tools.build_be_transport_graph --check` passes, and `B/be/transport_graph.json` has no diff. GEN's own `--check` needs Belgium's facts file, which you don't have: say in the pull request that you didn't run it.
- Run every `T/test_be_*.py`, `T/test_transport_ordered_take_up.py`, `T/test_transport_reference_selection.py`, `T/test_country_spec.py` and `T/test_spec_only_country_packages.py`, then `uv run ruff check .` and `uv run ruff format --check .`

## 10. The report and its marks

`tools/report_be_unemployment.py` has one function, `unemployment_report(person, before, after)`, and a command:

`python -m tools.report_be_unemployment PEOPLE.parquet --out REPORT.json`

- `PEOPLE.parquet` isn't an output of the graph, so add no node and no export column for it. Whoever runs a build writes it from the people on `be.family_benefits`, with weights from before and after `be.calibrate`. Say this in the help text.
- `person` has one row for each person of the finished build, everybody included: `person_id`, `person_household_id`, `age`, `sex`, `region_nuts1`, `community_code`, `labour_force_status`, `weeks_looking_for_work`, `usual_weekly_hours`, `enrolled_full_time`, `has_belgian_job`, `unemployment_pool_group`, the three flags and, if the build has it, `receives_legal_pension`. `before` and `after` are each person's household weight before and after calibration, from the columns `weight_before` and `weight_after`.
- Refuse a missing column, a weight that isn't finite or is below zero, a flag that isn't true or false, and a table with nobody under 18. Without everybody, families would look like people living alone.
- The published figures stand in the script as constants, each with its source and record set, the six Statbel counts included. The script works out each cell's rate from them, as section 4 shows. It doesn't read the build's own rates.
- Write one JSON file with sorted keys. Each mark has `model`, `published`, `limit`, `passed` and, if missed, `then`. A value exactly on its limit passes.

### Marks, fixed before any run

Don't loosen one, and don't drop one. **The three region marks and the four shares use `receives_unemployment_benefit_as_jobseeker`, with weights after calibration.** Only "Everybody paid" uses the final flag, because that flag adds the 38,717 others.

| Mark | Published (ONEM, 2025) | Limit | If missed |
|---|---:|---|---|
| Each of the seven cells, before calibration | Rate × the model's people in the cell | Within half of the heaviest person's weight in the cell | Stop: a code fault |
| Nobody has both flags, a Belgian job and a flag, or a pension and a flag | 0 people | 0 | Stop: a code fault. The pension part is `not measured` while the build has no pension column |
| Jobseekers in Brussels | 61,303.00 | 5% | The next run also fits the regions. The rule stays |
| Jobseekers in Flanders | 105,917.33 | 5% | The same |
| Jobseekers in Wallonia, German-speaking Community included | 120,856.91 | 5% | The same |
| Everybody paid, after calibration | 326,794 | 5% | A fault in the fit. A pass is no evidence for the rule |
| Under 25 | 7.40% (21,304.33 of 288,077.25) | 2.5 points | The rule failed this test |
| 60 and over | 12.40% (35,731.08) | 2.5 points | The rule failed this test |
| 50 and over | 32.47% (93,545.83) | 5 points | The rule failed this test |
| Living alone | 28.23% (81,312.00 of 288,068.91) | 5 points | The rule failed this test |

- "Living alone" means the only person in the model's household. ONEM's type is a legal status, so the match is loose.
- **If one of the last four misses,** the flag serves calibration only. A change to the rule must name a new test, because this one is used up.
- The build's own limits stay as they are: the largest weight at most 5 times the median, an effective sample of at least 3,000, a total weight within 2.5%, and each population target within 2%.
- **A cell that runs short stops the build.** There is no spare rule, and nobody changes a rate by hand.

### Printed without a mark

- For each cell: people, rate, number wanted, number taken, people in the pool, and taken ÷ pool. Before and after calibration.
- The count of everybody paid before calibration, beside 326,794. They needn't match, because the rates meet the model's own population.
- Jobseekers and others by code 1 to 3 and by interview status. Name `disabled`, `other_inactive` and `employed` in words: they are the known weakness.
- Jobseekers in code 1 with fewer than 13 weeks looking.
- Jobseekers who worked part of the year, beside ONEM's 37.6% unemployed for less than a year. The definitions differ.
- Jobseekers in households of two or more, beside ONEM's heads of household (25.6%) and cohabitants (46.2%). ONEM's two types depend on a relative's income, so the model can't tell them apart.
- Living alone, within each sex.
- Under 25 by region, beside 2,156.42 in Brussels, 7,519.67 in Flanders and 11,628.25 in Wallonia.
- Jobseekers in the German-speaking Community, beside 1,320.83. Expect too many there.
- Recipients with US self-employment profit, from the jobs step's flags `has_us_nonfarm_profit` and `has_us_farm_profit`. Never read an amount.

`T/test_be_unemployment_report.py` runs it on a few made-up people whose shares you can work out by hand. Test that each mark can pass and can miss, and that a value on the limit passes; that the shares and the region marks ignore somebody who has only the other flag; that Wallonia includes the German-speaking Community; that a couple with one recipient isn't living alone; and that the two weights aren't swapped.

Sources: ONEM, annual report 2025 (total and parts), and *Aperçu statistique 2025* (regions, ages, household types, sex), as packaged in PolicyEngine/chronicle under `packages/onem_rva`. Statbel, population on 1 January 2025. The 37.6% is from volume 2 of the annual report and isn't in Chronicle. Look it up there first, and leave that line out of the report if you can't find it.

## 11. What stays off, and what turns it on

Not part of this step: the regions as calibration targets (a missed region mark brings them in; then `community_code` joins the calibration inputs, and the new indicators get their own source line), a minimum number of weeks looking (to be settled before any benefit amount), benefit amounts, spending, and tax on benefits.

**The whole step is off, and a later change turns it on. Don't do any of this now.** Put this list in the pull request:

1. The pinned facts file holds ONEM's 2025 facts, and the jobs step is on. If the new facts file comes first, GEN writes the 21 rows and the target row parked. Each new row then needs an exemption in `reference_selection.json` with the same status and reason. Replace the target row's exemption too: it still has the status and reason of the 2024 row.
2. In GEN, set `UNEMPLOYMENT_STATUS` to `active` and `UNEMPLOYMENT_DECISION` to `session_reviewed_pr<number>`, the pull request whose rows were reviewed. Correct two texts: the calibration description, which says that every row but the population rows is parked, and `DEFERRED_JRC`, which names the 2024 count. Take the 22 rows out of the exemptions. Run GEN.
3. Set `B/be/donor_profile.json` to version 4 with `"weeks_looking_not_asked": "read_zero"`, unless another step has done it. Update `test_create_selects_the_adopted_be_mc8_donor_profile` in `T/test_be_create_inputs.py`.
4. Run BUILDER, after GEN. Update the golden file.
5. In `T/test_be_target_references.py`, update `_label`, the label counts, the row counts, the lists of active and exempt rows, and `test_jrc_is_deferred_and_august_gaps_are_named`, which expects the 2024 status.
6. Add groups to `be_decided_rows.json`: one for each of the five contracts, the target row included, each with an independent review. In `T/test_be_decided_rows.py`, update `_PERMITTED`, `test_packaged_records_hold_up` and the counts of listed rows. `_group` must also take a contract, because it expects one group for `target_references` and there will be two. `test_undecided_row_switched_on_is_refused` names the ONEM target row, so give it another parked row.
7. Replace the made-up ONEM facts in the rate test with a byte copy of the real ones.

**One gate to expect.** With the step on, `donor_support_bounds` will report `receives_unemployment_benefit`. The support walk goes from the flag to the job flag and on to US pay, whose class before calibration is `pending`. Don't excuse the column in `checks.json` and don't change the shared gate. Compose the step in a test, read the roster with `_support_roster`, and write in the pull request which sources it names.

## 12. What you must not decide

- The rule: who is in the pool, the ages, equal chances, the single sex split, and the order jobs, pensions, unemployment.
- A mark, a limit, or what a miss leads to.
- Fitting anything but the national row.
- Whether the step is on, and any decision label. Write no `adopted_` or `session_reviewed_` label, and make up no review.
- Anything in shared code. If a shared kernel or the compiler refuses these rows, stop and say so in the pull request, with the message and the smallest failing case.

## 13. The pull request

- It states the marks, what the step leaves out, the switch-on list of section 11, and the known weaknesses: code 2, students, one sex split, the German-speaking Community and the region of the others.
- It says which test caught each wrong build you tried, and what you didn't run.
- Every figure in the change is made up, or published with its source. None comes from a Belgian build or the US donor file.
