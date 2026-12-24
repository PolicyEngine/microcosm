# Build brief: who has a job in Belgium's model

Repository: PolicyEngine/microcosm. Policy year 2025. This brief stands alone. Read `docs/agent-guide.md` first.

Short paths: `BUILDER` is `tools/build_be_transport_graph.py`. `GEN` is `tools/generate_be_target_references.py`. `B/` is `packages/microcosm-build/src/microcosm/build/`. `T/` is `packages/microcosm-build/tests/engine_free/shared/`. `F/` is `packages/microcosm-build/tests/fixtures/`. `GOLDEN` is `packages/microcosm-build/tests/golden/be_country_spec.json`. RSZ and ONSS are the Dutch and French names of one office, Belgium's National Social Security Office.

## 1. What the step does, and why

1. Today everybody in the US donor with any pay in the year gets Belgian pay. So US work rates decide how many people work in Belgium.
2. This step decides who has a Belgian job. It writes one true-or-false column, `has_belgian_job`.
3. Belgian figures decide **how many**: ONSS employees living in Belgium over Statbel residents, in 72 cells (3 regions, 2 sexes, 12 age bands). The count of employees is the average of the four quarter ends of 2025: 4,023,740.5 people (ONSS, quarterly labour market analysis, table 6, CC BY 4.0).
4. US answers decide **who comes first** in each cell: people employed at the interview, then others with pay, then people without pay as a last resort. Inside a class, a keyed random number per surveyed person decides. All copies of one person get the same number.
5. The amount of US pay never decides who has a job. Only whether it is above zero is read.
6. The step runs before calibration. After it, the pay map gives Belgian pay to everybody with a Belgian job, and zero to everybody else.
7. The step is **off** in the packaged graph: Belgium's pinned facts don't hold the counts yet. Your pull request adds the code, the switch and the tests.

## 2. Starting branch

You need two pull requests that weren't on `main` when this was written (`main` at `bbeae4aa912f5b4c0b97557e684c5b5905069f4f`). They merge together without a conflict.

| Pull request | Branch | Commit this brief was checked against | What you need from it |
|---|---|---|---|
| microcosm#2337 | `donor-profile-v4-job-search` | `adceb260b2e0ff13b8f600d148b523c549bb75bb` | `labour_force_status` and `weeks_looking_for_work`, under donor profile version 4 |
| microcosm#2349 | `ordered-take-up-kernels` | `8904cf35976e66ae95ee354720be874adc13e5e0`. The branch has moved since: more tests, and one composition check is tighter. Use its newest commit whose checks are green | `takeup.assign_ordered@1`, `transport.quantile_map@3`, `transport.positive_flags@1` |

```bash
git fetch origin main donor-profile-v4-job-search ordered-take-up-kernels
git switch -c be-jobs origin/main
git merge --no-edit origin/donor-profile-v4-job-search
git merge --no-edit origin/ordered-take-up-kernels
git rev-parse HEAD > /tmp/be-jobs-base     # the base for every "nothing moved" check
uv sync --all-packages --locked
```

- If one of them is on `main`, skip its merge line.
- Run the commands in section 9 once on this base. If a test fails there, say so in the pull request. Don't fix it here.
- Push early and open a **draft** pull request to `main`. After either branch merges, merge `main` into yours. Don't rebase.

## 3. Facts the step will read

The facts come from PolicyEngine/chronicle. **Belgium's pinned feed (`B/be/chronicle_feed.json`) has none of them yet, and you can't rebuild it.** So you test your code with made-up facts of exactly this shape.

**Employees** (chronicle#514, one fact per quarter, sex, age class and place of residence, 4 x 2 x 12 x 47 = 4,512):

| Field | Value |
|---|---|
| `observed_measure` | `source_name` `rsz_employment_by_residence`; `source_measure_id` `employed_workers`; `source_concept` `rsz.employed_workers`; `unit` `count` |
| `entity` | `name` `person`, `role` `employee` |
| `period` | `type` `quarter`, `value` `2025-Q1` to `2025-Q4` |
| `geography` | `level` `country`, `id` `BE`, `vintage` `current` |
| `layout.record_set_spec_id` | `rsz.t6.residence_district.v1` |
| `layout.record_set_id` | `rsz.t6.2025Q1.<h>.employed_workers`. One record set per quarter, sex and age class. `<h>` is the first 16 characters of `sha256(json.dumps(["2025Q1", "Man-Homme", "20-24"], ensure_ascii=False))`, here `1c422db5b5705f2b` |
| `dimensions`, in this order | `rsz.age_class`, `rsz.residence_district`, `rsz.residence_region`, `rsz.sex` |
| `rsz.sex`, `rsz.age_class` | The labels in `JOB_SEXES` and `JOB_AGES`, section 5. Always text, "-20" too |
| `rsz.residence_district` | 43 districts as `nis_` and five digits, and four other places: `not_locatable`, `neighbouring_countries`, `other_european_countries`, `outside_europe` |
| `rsz.residence_region` | `BE1`, `BE2` or `BE3` for the 43 districts. **The four other places don't have this dimension at all** |
| `assertion`, `aggregation.method` | `observation`, `sum` |

The rule for the id is only for the made-up facts. `GEN` finds facts by `record_set_spec_id` and copies their id.

**Residents on 1 January 2025** (Statbel; ages 15 to 59 in chronicle#514, 60 and over already on Chronicle's `main`):

| Field | Value |
|---|---|
| `observed_measure` | `source_name` `statbel_population_structure`; `source_measure_id` `people`; `source_concept` `statbel.population_structure.population`; `unit` `count` |
| `entity`, `period` | `person`; `calendar_year`, the number `2025` |
| `geography` | `level` `nuts1`, `id` `BE1`, `BE2` or `BE3`, `vintage` `NUTS_2024` |
| `layout.record_set_id` | `statbel.population_structure.cy2025.people.by_nuts1_age_sex_15_to_59`, and the same with `_60_plus` in place of `_15_to_59` |
| `dimensions` | `person.sex` (`male`, `female`) and `person.age_band` (Statbel's bands in `JOB_AGES`) |

**Which district is in which region,** in thousands (11 is 11000):

- `BE1` (1): 21.
- `BE2` (22): 11 to 13, 23, 24, 31 to 38, 41 to 46, 71 to 73.
- `BE3` (20): 25, 51 to 53, 55 to 58, 61 to 64, 81 to 85, 91 to 93.

**Published averages of the four quarter ends of 2025** (ONSS table 6), to check the real facts later: Brussels 353,558.00; Flanders 2,486,419.75; Wallonia 1,183,762.75; under 20 30,143.00.

## 4. Files to change, in this order

| # | File | Change |
|---|---|---|
| 1 | `GEN` | The rows and their wiring. Section 5 |
| 2 | `test_support/microcosm_build/be_jobs_on.py` (new) | Made-up facts, and a helper that turns the step on in memory. Section 8 |
| 3 | `BUILDER` | The nodes, the switch, the guards and two control runs. Sections 6 and 7 |
| 4 | `tools/report_be_jobs.py` (new) | The report and the marks. Sections 10 and 11 |
| 5 | `tools/report_be_work_income.py` | One caveat that depends on the step. Section 10 |
| 6 | `T/test_be_jobs.py`, `T/test_be_jobs_report.py` (new) | Section 9 |
| 7 | `T/test_be_pay_map.py` | One line. Section 7 |
| 8 | `changelog.d/be-jobs.added.md` (new) | One paragraph: what the step does, that it's off, and what turns it on |

**Change nothing under `packages/*/src`, and no golden file or existing fixture.** With the step off, the packaged graph, the reference files and the donor profile stay as they are. Add no file to `B/be/` either: it would move `GOLDEN`. The classes and cells are constants in `BUILDER`, written into the nodes as canonical JSON, as for `be.work.flags`.

## 5. The declarations: 360 rows, made by a rule

`GEN` writes them at the end of `precal_references.json`, after the pension rows, and only when the feed holds the facts.

```python
JOB_SPEC = "rsz.t6.residence_district.v1"
JOB_QUARTERS = tuple(f"{POLICY_YEAR}-Q{quarter}" for quarter in (1, 2, 3, 4))
JOB_SEXES = {"male": "Man-Homme", "female": "Vrouw-Femme"}
JOB_DISTRICTS = {"BE1": (...), "BE2": (...), "BE3": (...)}   # section 3, as "nis_21000"
JOB_OTHER_PLACES = (
    "neighbouring_countries", "not_locatable", "other_european_countries", "outside_europe",
)
# Name, ONSS's class, first age, age after the last, Statbel's bands.
JOB_AGES = (
    ("15_19", "-20", 15, 20, ("15_19",)),   # ONSS's "under 20" stands for 15 to 19
    *(
        (f"{age}_{age + 4}", f"{age}-{age + 4}", age, age + 5, (f"{age}_{age + 4}",))
        for age in range(20, 70, 5)
    ),
    ("70_plus", "70+", 70, None, ("70_74", "75_79", "80_84", "85_plus")),
)
JOB_CONTRACT = "rsz_employees_by_residence_region_sex_age"
JOB_RESIDENTS_CONTRACT = "statbel_residents_by_region_sex_job_age"
JOB_LABELS = {
    JOB_CONTRACT: (
        "RSZ/ONSS employees living in Belgium at each quarter end of 2025, by "
        "region of residence, sex and age (job rates, above the line)"
    ),
    JOB_RESIDENTS_CONTRACT: (
        "Statbel residents on 1 January 2025 by region, sex and age (job rates, "
        "below the line)"
    ),
}
JOB_EMPLOYEES_USE, JOB_RESIDENTS_USE = "job_rate:employees", "job_rate:residents"
JOB_STATUS = "requires_job_step_release"
JOB_DECISION = SESSION_DECISION
JOB_REASON = (
    "The job step is off. be.jobs.choose reads this row only when all 360 rows of "
    "the step are active and none is exempt. Turning them on needs an independent "
    "review of the rows."
)
JOB_NOTE = (
    "be.jobs.choose reads this row before calibration: ONSS's employees living in "
    "Belgium, averaged over four quarter ends, over Statbel's residents. It is never "
    "fitted."
)
```

**Row names.** `{contract}__{region}__{sex}__{age}`, region in lower case. Employee rows add the quarter: `...__be2__female__35_39__2025q1`. Put the two rules in `job_employees_name(region, sex, age, quarter)` and `job_residents_name(region, sex, age)`. `BUILDER` imports them, so the names can't drift.

- **`identity`, with the fact's own `aggregate_fact_key` (162 rows):** 96 employee rows for Brussels (one district) and 66 resident rows for ages 15 to 69 (one band). `_unpinned` in `T/test_be_target_references.py` refuses a selector with neither a key nor a list of values.
- **`sum` (198 rows):** 96 employee rows for Flanders (22 districts), 96 for Wallonia (20) and 6 resident rows for 70 and over (4 bands).
- **Don't use `linear_combination`:** the shared compiler refuses operands from different periods. The kernel averages the quarters.

```python
def _job_row(facts, **fields):
    """An identity row on one fact, or a sum over several."""
    row = _reference(facts[0], **fields)
    if len(facts) > 1:
        row["ledger_selector"] = _member_selector(facts)
        row["value_operation"] = "sum"
        row["expected_member_count"] = len(facts)
    row["period_match_policy"] = "exact"
    return row
```

Fields of every row: `entity="person"`, `measure="people"`, `family="employee_rates"`, `reference_set="precal"`, `status=JOB_STATUS`, `method_card="BE-MC3"`, `method_card_status=JOB_DECISION`, `measure_kind="prepared_column"`, and `reason=JOB_REASON` while parked or `note=JOB_NOTE` once active. Category: `onss.employment` for employees, `statbel.demography` for residents. Metadata to add: `precal_use` (one of the two uses above), `ageing` and `source_snapshot`, and **no other key**: `T/test_be_decided_rows.py` treats any other as unknown.

`_reference` and `_member_selector` fill the rest of a row. The two texts are:

| Metadata | Employees, by quarter | Residents |
|---|---|---|
| `ageing` | `none: quarter-end stock, 2025-Q1` | `none: residents on 1 January 2025` |
| `source_snapshot` | `RSZ/ONSS employees living in the region at the end of 2025-Q1` | `Statbel residents of the region on 1 January 2025` |

**`job_references(inventory)`** returns `(rows, labels)`, with `JOB_LABELS` as the labels. Order: employees by region, sex, age and quarter, then residents by region, sex and age. Its rules:

1. **No fact with `JOB_SPEC` in the feed: return `([], {})`,** as today. Resident bands alone don't count: they can arrive earlier.
2. The employee facts must be exactly 4 x 2 x 12 x 47 cells: every quarter, sex, class and place once. Any missing or extra one raises an error that names it.
3. Each district's `rsz.residence_region` must be the one in `JOB_DISTRICTS`. The four other places must not have the dimension, and no row may read them.
4. Each fact must be an observed quarterly count of persons (`unit` `count`, `entity` `person`, `assertion` `observation`), as `_wage_classes` checks for table 17.
5. **In every quarter, sex and age class, the 47 places must add up to table 17's total over all its pay classes,** unknown pay included. Use `_wage_classes(inventory, quarter)`. This catches a source that reads the label "-20" as a number in some quarters, which loses people under 20 without an error.
6. If the employee facts are there but a resident band is missing, raise an error.

**The wiring** is a small function, `add_job_references(precal, labels, description, inventory)`. It returns the first three with the job rows, their labels and one more sentence added, or unchanged when there are no rows. `build_reference_documents` calls it once, with `description["precal"]`, after it has made `description` and before the loop that builds the documents. The sentence:

```python
" The job step's 360 rows are RSZ/ONSS employees living in Belgium at the four quarter "
"ends of 2025, by region, sex and age, and Statbel's residents on 1 January 2025. "
"be.jobs.choose reads them before calibration, and only when all are active."
```

Change nothing else in `build_reference_documents`: without the facts, every generated byte must stay the same.

## 6. The nodes

Three new nodes run on `be.central`, right after its boundary and before `be.targets.prepare`. One existing node changes. With the step on, the graph has 59 nodes instead of 56.

| Node | Kernel | Reads (person) | Writes (person) |
|---|---|---|---|
| `be.jobs.flags` | `transport.positive_flags@1` | `employment_income`, `nonfarm_self_employment_income`, `farm_self_employment_income` | `has_us_pay`, `has_us_nonfarm_profit`, `has_us_farm_profit` (bool) |
| `be.jobs.pool` | `transport.group_columns@1`, group `household` | `age`, `enrolled_full_time`, `usual_weekly_hours`, `labour_force_status`, `weeks_looking_for_work` and the three flags | `us_work_class` (int64) |
| `be.jobs.choose` | `takeup.assign_ordered@1`; artifact input `surface` from `be.facts.precal` | `take_up_seed`, `age`, `sex`, `region_nuts1`, `us_work_class` | `has_belgian_job` (bool), `belgian_job_class` (int64), `belgian_job_draw` (float64) |
| `be.earnings.map` (changed, stays on `be.family_benefits`) | `transport.quantile_map@3` instead of `@2` | `employment_income`, `has_belgian_job`, `belgian_job_draw` | `employment_income`, rewritten, as today |

### The classes

"Pay" is `has_us_pay`. "Profit" is either self-employment flag. A **loss** isn't above zero, so it bars nobody.

| Test, in this order. The first that holds decides | Code |
|---|---:|
| Under 15 | 9, barred |
| Pay, and a full-time student or no usual hours | 4 |
| Pay, `employed` at the interview, no weeks looking for work | 1 |
| Pay, `employed` at the interview, some weeks looking | 2 |
| Pay, any other status | 3 |
| No pay, and any of these: a profit, 65 or over, full-time student, `disabled`, `retired` | 9, barred |
| No pay, usual hours above zero | 6 |
| No pay, no hours, `employed` at the interview | 5 |
| No pay, no hours, `unemployed` | 7 |
| No pay, no hours, `other_inactive` | 8 |
| No pay, no hours, `not_classified` | 9, barred |

A cell is filled in the order 1 to 8. Code 5 comes before 6 because those people said that they have a job, which is what a quarter-end count measures. Codes 5 to 8 are "the last resort".

```python
JOB_FLAGS_NODE = "be.jobs.flags"
JOB_FLAGS = {
    "has_us_pay": PAY, "has_us_nonfarm_profit": NONFARM, "has_us_farm_profit": FARM,
}
JOB_POOL, JOB_CLASS_COUNT, JOB_BARRED, JOB_FIRST_AGE = "us_work_class", 8, 9, 15
JOB_FLAG, JOB_CLASS = "has_belgian_job", "belgian_job_class"
JOB_DRAW, JOB_STREAM = "belgian_job_draw", "be:jobs:v0"
```

- `job_flags_node()`: parameters `entity` `person` and `flags`, the canonical JSON of `{flag: amount column}` from `JOB_FLAGS`.
- `job_pool_expression(run="main")` gives the table above as nested `["where", test, code, otherwise]` lists, as `work_flags_node` does. The kernel has no "less than", so "under 15" is `["le", ["column", "age"], 14]`. It compares text with `eq`, takes three or more terms in one `or`, and doesn't mind an input column that the expression leaves out.
- `job_pool_node(run="main")` calls `person_columns_node` with that expression and the same input columns in every run. Give `person_columns_node` a keyword `population=FAMILY_BENEFITS`, and pass `"be.central"` here. Its callers today stay the same.

### The choice

```python
def job_cells():
    """The 72 cells, each with the rows that give its rate."""
    return [
        {
            "name": f"{region.lower()}__{sex}__{age}",
            "predicates": [
                predicate("region_nuts1", "eq", region),
                predicate("sex", "eq", sex),
                predicate("age", "ge", lower),
                *([] if upper is None else [predicate("age", "lt", upper)]),
            ],
            "numerator": [
                job_employees_name(region, sex, age, quarter) for quarter in JOB_QUARTERS
            ],
            "denominator": [job_residents_name(region, sex, age)],
        }
        for region in REGIONS
        for sex in JOB_SEXES
        for age, _, lower, upper, _ in JOB_AGES
    ]


def job_assignment():
    return {
        "seed_column": "take_up_seed",
        "seed": 0,
        "stream": JOB_STREAM,
        "class_column": JOB_POOL,
        "classes": list(range(1, JOB_CLASS_COUNT + 1)),
        "barred_class": JOB_BARRED,
        "input_domains": {
            "age": {"kind": "nonnegative_integer"},
            "region_nuts1": {"values": list(REGIONS)},
            "sex": {"values": ["female", "male"]},
        },
        "eligible": [predicate("age", "ge", JOB_FIRST_AGE)],
        "cells": job_cells(),
        "mode": "ordered",
        "outputs": {"flag": JOB_FLAG, "class": JOB_CLASS, "draw": JOB_DRAW},
    }
```

`job_choice_node()` has two parameters: `assignment`, the canonical JSON as text, and `assignment_sha256`, the hash of those bytes. Its artifact input is `edge("surface", "facts.precal")`.

What the kernel does with this:

- A cell's rate is the mean of its four numerator rows over its denominator. It wants that rate times its weighted people, barred people included.
- It takes people in order of class and then random number, up to the weight nearest the number wanted.
- For people under 15, `belgian_job_class` is 0, because they aren't eligible. For everybody else it equals `us_work_class`.
- **If a cell runs out of people, it stops the build and names the cell.** There is no spare rule.

### The pay map

`pay_nodes(released, jobs=False)`. With `jobs`, only `be.earnings.map` differs: kernel `@3`, inputs `(column, JOB_FLAG, JOB_DRAW)`, and two more parameters, `"flag_column": JOB_FLAG` and `"fill_column": JOB_DRAW`. Without `jobs`, the node must equal today's exactly.

`belgian_job_draw` is between 0 and 1. So a person with a Belgian job and no US pay ranks below everybody with one dollar of pay or more. Use the random number itself. Don't scale it by pay.

### In `documents()`

```python
jobs = jobs_step_released(precal, selection)
if jobs:
    if not released:
        raise ValueError("The job step needs the pay step, which writes everyone's pay.")
    check_job_profile(read("donor_profile"))
    check_job_rows(precal)
```

- Put this block right after `released` is set, before anything uses the rows.
- Node list: `boundary("central", "open"), *jobs_nodes(jobs), *calibration_nodes(), ...` and `*pay_nodes(released, jobs)`. `jobs_nodes(jobs)` returns the three nodes, or `[]`.
- While the step is on, replace the pay line in `pending_outputs` by: `"The export leaves out pay, contributions and income tax. Pay is mapped to RSZ's 2025 pay classes for people with a Belgian job and is zero for everyone else. Before calibration, one node reads whether pay and self-employment income are above zero, and no amount."` Add: `"Employees living in Belgium only: people who work across the border, staff of international bodies and students with a student contract have no Belgian job here."`
- **Don't export the new columns.** Belgium's graph declares no `export_contract`, and pay isn't exported either.
- The docstring of `run_documents` says that geography support is the only reader of `be.facts.precal` before calibration. Change it: the job step reads the file too, but no pay run changes a job row.

## 7. The switch and the guards

### The switch

`jobs_step_released(references, selection)` works like `pay_step_released`: **the rows are the switch, so there is no flag to forget.** It looks at the rows whose `metadata.precal_use` is one of the two job uses or whose `contract_target_id` is one of the two job contracts.

| Rows found | Answer |
|---|---|
| None, as today | `False` |
| Exactly the 360 expected names, all parked with one status, all exempt in `reference_selection.json` | `False` |
| Exactly the 360 expected names, all `active`, none exempt | `True` |
| Anything else: some rows, a wrong name, a mix, an active row that is exempt | `ValueError` |
| A row without its own `activation_status`, or with an empty one | `ValueError` that names it |

The expected names are those in `job_cells()`. **This switch is the only guard on the rows' status:** the shared activation check doesn't see the names in a cell's `numerator` and `denominator`.

### New guards

| Guard | Refuses | Its test |
|---|---|---|
| `check_job_profile(profile)` | A donor profile whose `choices` lack `weeks_looking_not_asked: read_zero` | `test_the_step_needs_the_job_search_answers` |
| `check_job_rows(references)` | A row whose selector doesn't match its cell: source, concept, entity, quarter or year, region, sex, age class or bands, and the exact list of districts. **The kernel compares only units, and ONSS's count of posts has the same unit as its count of employees** | `test_each_rate_reads_employees_of_its_own_cell` |
| `check_jobs_nodes(graph, jobs, receipts)` | Any `be.jobs.*` node, or any writer of one of the seven new columns, that isn't exactly `jobs_nodes(jobs)`; a pay map on `@3` without the step, or on `@2` with it; **two draws with one stream name**, because their numbers would be the same and shared code doesn't stop it. The names are the `stream` of every `takeup.assign_ordered@1` assignment and the `program` of every row in `receipts["programs"]`: all must differ | `test_the_graph_holds_the_job_nodes_or_none`, `test_no_two_draws_share_a_stream` |

Call `check_jobs_nodes` beside `check_pay_nodes`.

### Guards that change

**`check_money_reads`** wants every reader of money to run after calibration. `be.jobs.flags` must run before it.

- Add it to the local `readers`, with `set(JOB_FLAGS.values())`. Not to `MONEY_READERS`: `check_pay_nodes` needs that list to be exactly the pay readers, in graph order.
- If `row["id"] == JOB_FLAGS_NODE`, the whole node must equal `job_flags_node()`. Every other reader keeps today's rule.
- Refuse `transport.positive_flags@1` under any other node id. The shared composition check exempts that kernel by name, so Belgium must say who may use it.
- These tests exist already and must pass unchanged: `test_builder_refuses_money_inputs`, `test_calibration_and_export_nodes_never_read_money`, `test_a_listed_money_reader_must_run_after_calibration` and `test_naming_a_reader_does_not_open_a_barred_column`, all in `T/test_be_transport_graph.py`.

**One existing test changes.** `check_pay_nodes` stays as it is, but `test_only_the_map_may_write_pay` in `T/test_be_pay_map.py` replaces `pay_nodes` with `lambda released: nodes`. Make it `lambda released, jobs=False: nodes`.

**Guards you must not touch:** `check_pay_nodes`, `check_comparison_ancestry`, `check_calibration_reads`, `check_money_inputs`, `validate_rules`, everything in `B/transport/`, and the lists in `T/test_be_decided_rows.py`.

### Two control runs

`job_run_documents(name)` returns `{"transport_graph.json": graph}`, a copy in which only `be.jobs.pool` differs. It refuses an unknown name, and any name while the step is off.

| Run | `us_work_class` |
|---|---|
| `merged_classes` | Codes 1 to 4 become 1. The rest as in the main run |
| `random_in_cell` | 9 for everybody under 15 or with a self-employment profit, with or without pay. 1 for everybody else, whatever their US work: also students, people past 65, disabled, retired and not classified people |

Both keep the stream, the cells and the numbers. Keep them out of `run_documents`. Don't use the kernel's own `control` mode: it keeps barred people barred, so it wouldn't ignore US work.

## 8. Made-up facts and the step turned on in memory

New file `test_support/microcosm_build/be_jobs_on.py`. Model it on `be_pay_off.py`.

- `job_facts()` returns made-up facts in the shape of section 3: 4,512 for employees, 54 and 36 for residents, and 576 for table 17 (4 quarters x 6 pay classes x 12 ages x 2 sexes, `record_set_spec_id` `rsz.t17.daily_wage_class.v1`, one record set per class and sex, name ending in `.employed_workers`). Put each table 17 total in its first class and zero in the others, so rule 5 of section 5 holds. Compute each value from its quarter, district, sex and age, so that **all 72 rates differ**, lie between 0.05 and 0.80, and differ between quarters. Never copy a published count.
- Give each fact the fields that `_synthetic_fact` in `T/test_be_target_references.py` writes, plus `semantic_fact_key` and the `record_set_spec_id` in `layout`. Make both keys from a hash of the cell.
- `jobs_on_documents()` returns the documents to change, as copies:
  - `precal_references`: call `add_job_references` on the packaged rows, labels (`hierarchy.target_labels`) and description, set the 360 rows `active` (note in place of reason, no `parking_reason`), and rebuild `hierarchy` with `generator._hierarchy(rows, labels)` over all rows, old and new;
  - `reference_inventory`: one more `resolved_reads` entry per job row, made by `generator._resolved_row(generator.Inventory(job_facts()), row, "precal")`;
  - `donor_profile`: `"version": 4` and `"weeks_looking_not_asked": "read_zero"` among its `choices`.
- `turn_jobs_on(monkeypatch, tmp_path)` serves them with `be_pay_off.serve`. `reference_selection` doesn't change.

**Don't use the made-up table 17 for the pay map.** Its top classes are empty, so the map's tail fit refuses, and the packaged pay rows name other record sets. For the tests that run `be.earnings.map`, build one surface from the five packaged pay rows and the 360 job rows. Compile them on the facts in `F/be_rsz_t17_daily_wage_2025q1_q4.jsonl.gz`, read as `T/test_be_pay_map.py` does, plus `job_facts()` without its table 17. Give everybody with US pay at least one dollar.

To compose the graph with the step on, copy `_compose` from `T/test_be_work_income.py` into the new test file and add these types for `be.create`'s columns: `labour_force_status` `string`, `weeks_looking_for_work` `int64`, `enrolled_full_time` `bool`.

## 9. Tests

New file `T/test_be_jobs.py`. **Break each thing once by hand, in memory, and list in the pull request which test caught it.**

**Test each new guard twice:** by calling it, and through `builder.documents()` with the step on, so that a guard which nobody calls fails. Serve a row on another concept, a donor profile of version 2, and a `receipt_contract` in which one program is renamed to `be:jobs:v0`. For the nodes, patch `calibration_nodes` to add a `be.jobs.extra` node, as `test_the_builder_refuses_diagnostic_rows_before_calibration` does. Match the new guard's own message: another guard may refuse the same input later.

- `test_the_packaged_step_is_off`: no job rows, no `be.jobs.` node, the switch says `False`, `be.earnings.map` on `@2`.
- `test_no_facts_means_no_rows`: also with only the resident bands in the feed.
- `test_the_rule_makes_360_rows`: names, order, 162 identity rows and 198 sums, member counts, each employee row on one quarter.
- `test_the_generator_adds_the_rows_at_the_end`: `add_job_references` with and without job facts; and, by reading its source, `build_reference_documents` calls it once.
- `test_a_feed_with_a_missing_or_moved_cell_is_refused`: drop one cell; give one district another region; use the number -20 as a label; make under-20s 0 in one quarter; drop a resident band.
- `test_people_abroad_are_never_counted`: raise the four other places by a million, and table 17 with them: no compiled row changes.
- `test_each_rate_is_the_mean_of_four_quarters`: compile the rows and compare all 72 rates with rates worked out from `job_facts()` by hand.
- `test_each_rate_reads_employees_of_its_own_cell`: `check_job_rows` refuses a row on another concept, sex, region, age, quarter or district list; all 288 numerator names start with `JOB_CONTRACT`, all 72 denominators with `JOB_RESIDENTS_CONTRACT`.
- `test_some_job_rows_never_release_the_step`: 1, 359, a mix, an exempt active row, a renamed row, an empty status.
- `test_the_step_needs_the_job_search_answers`.
- `test_the_step_needs_the_pay_step`: start from `pay_off_documents()` and add the 360 active rows to its `precal_references`.
- `test_the_graph_holds_the_job_nodes_or_none`: with the step on, 59 nodes in the order of section 6; only the three nodes, `be.earnings.map` and the `pending_outputs` lines differ from the package.
- `test_only_the_flags_node_reads_money_before_calibration`: refuse `be.jobs.pool` reading `employment_income`; the flags node with another column, on another population, under another kernel, or with a `float64` output; and a second `transport.positive_flags@1` node.
- `test_no_two_draws_share_a_stream`.
- `test_the_class_of_each_person`: the people below, through the real node.
- `test_each_control_pool_gives_its_codes`: the same people through each control's real pool node get the codes that section 7 gives them.
- `test_each_control_changes_only_the_pool`.
- `test_a_cell_that_runs_out_stops_and_names_itself`: bar everybody in one cell but a few.
- `test_every_cell_gets_its_number`: people with uneven weights in all 72 cells; each cell within half of its heaviest person's weight. Group the people by their own region, sex and age, and take the rates from `job_facts()`, not from `job_cells()` or the receipt. Catches: a wrong rate, wrong weights, or men's rows used for women.
- `test_pay_follows_the_job`: run the four nodes; pay is above zero for exactly the people with a Belgian job.
- `test_people_without_us_pay_rank_last`: nobody chosen from codes 5 to 8 has more mapped pay than anybody chosen from codes 1 to 4.
- `test_doubling_every_us_dollar_changes_nothing`: same people, same euros (mark F).
- `test_both_copies_of_a_person_get_one_number`.
- `test_the_step_composes_before_calibration`: the shared composition accepts the graph; the three nodes are ancestors of `be.calibrate` and `be.earnings.map` isn't, by the compiler and by `builder.calibration_ancestors`.
- `test_the_seven_pay_runs_still_build`: each run of `tools/be_pay_scenarios.json` builds with the step on and keeps `@3`. Where a run returns no graph, it uses the one from `builder.documents()`.

People for the class table. Where a line doesn't say, the person is `employed`, looked for work in no week, and has no profit and no full-time study.

| Code | Age, US pay, usual hours |
|---:|---|
| 1 | 15, pay, 10 hours. 40, pay and profit, 38 hours. 70, pay, 20 hours |
| 2 | 40, pay, 38 hours, 1 week looking |
| 3 | 40, pay, unemployed, 38 hours. 40, pay, not classified, 20 hours. 64, pay, retired, 20 hours |
| 4 | 22, pay, student, 15 hours. 40, pay, 0 hours |
| 5 | 40, no pay, 0 hours |
| 6 | 40, no pay, 20 hours. The same, not classified. The same, with a loss of 500 |
| 7 | 40, no pay, unemployed, 0 hours |
| 8 | 64, no pay, other inactive, 0 hours |
| 9 | 14, pay, 10 hours. 14, no pay, other inactive, 0 hours. 65, no pay, other inactive, 0 hours. 70, no pay, 20 hours. 40, no pay, not classified, 0 hours. 40, no pay, disabled, 20 hours. 60, no pay, retired, 0 hours; and 20 hours. 20, no pay, student, 10 hours. 40, no pay, profit of 500, 20 hours. The same, with a farm profit of 1 and a non-farm loss of 500 |

New file `T/test_be_jobs_report.py`:

- each mark on a small table worked out by hand, once passing and once just missing its limit; and each refusal of section 10;
- `test_the_marks_read_calibrated_weights`: one table where G, I and J pass at calibrated weights and miss at starting weights, and one the other way round;
- `test_the_rule_must_be_closer_than_the_random_run`: once closer on G, I and J; once farther on one of them; once equal, which is a miss.

Run `uv run ruff format` on your files first. Then, with at most four pytest workers:

```bash
T=packages/microcosm-build/tests/engine_free/shared
uv run pytest $T/test_be_*.py
uv run pytest $T/test_transport_*.py
uv run pytest $T/test_country_spec.py $T/test_spec_only_country_packages.py
uv run ruff check . && uv run ruff format --check tools test_support packages/microcosm-build/tests
```

## 10. The report

New file `tools/report_be_jobs.py`, in the style of `tools/report_be_work_income.py`: plain functions on finished tables.

```python
def jobs_report(person, household, *, starting, calibrated, rates, receipt, controls, annual_factor):
    """One dictionary: marks, counts and labels. Writes nothing."""
```

- `person`, `household`: the tables on `be.family_benefits`. `starting`, `calibrated`: each person's weight before and after calibration, in the table's order. Reuse `one_per_person`.
- `rates`: the name and value of each of the 360 rows, from `be.facts.precal`'s surface. The report averages the quarters itself. Type no count of employees into it.
- `receipt`: `be.jobs.choose`'s receipt. `controls`: the same `person` columns from the two control runs, or `None`. Use the same weights for them.
- A small `main` reads files named on the command line (Parquet for tables, JSON for the rest) and writes one JSON file. It finds no build by itself, and refuses an output file that exists.
- It refuses a table without `has_belgian_job`, a job without pay, pay without a job, persons in another order between runs, and missing or repeated weights.

**What it always holds**

1. Every mark of section 11: the model's figure, the published figure, the limit, and `pass`, `miss` or `not measured`.
2. This sentence: `"In N of 72 cells the first class alone fills the cell. There the US answers decide little: a random number chooses among people who all had a job at the US interview."` N counts the cells where the receipt's `available` for class 1 is at least `wanted`.
3. This one: `"The counts match because the draw aims at them. That is not evidence for the rule."`
4. By cell, from the receipt: the rate, the number wanted and got, and for each class the weight available and taken.
5. People with US pay and no Belgian job: how many, and how many of them have self-employment profit. The rules now treat that profit as their main activity.
6. People whose self-employed contributions (`belgium_self_employed_selected_annual_social_contribution`) are higher than all they earn (mapped pay plus the two normalized self-employment columns): how many, and their contributions. Say that the total of those contributions can't be read without this.
7. People with a loss from self-employment and no US pay who weren't barred.
8. Mean pay per region, and pay in total. Label it "compared, never fitted".
9. Both control runs, on the same marks, side by side. Under `random_in_cell` nobody has a code from 5 to 8, so mark D is `not measured` there.

**Definitions**

- "Works" (marks G and H): has a Belgian job, or either self-employment income column isn't zero.
- A **mother** is a woman of 25 to 49 whom somebody under 18 in her household names in `parent_1_person_id` or `parent_2_person_id`. **Partnered** means `partner_person_id` isn't missing; otherwise she is lone.
- For mark G, use only households whose source year is 2024 or 2025. Rows from a survey year without the pointer `PECOHAB` leave `partner_person_id` empty for unmarried couples (see `transport.py` in `packages/microcosm-frame`), so a cohabiting mother there would look alone. The year is the first item of the JSON text in `household.source_household_id`, such as `[["int","2024"],["int","101"]]`.
- An **employee at EUR 200 a day or more** has a Belgian job and mapped pay of at least 200 times `annual_factor` in `B/be/earnings_bands.json` (224.1 today, so EUR 44,820).

In `tools/report_be_work_income.py`, give `comparison_rows` a keyword `jobs=False`. With `jobs=True`, the caveat of `rsz_people_with_pay` becomes: `"RSZ counts people employed in Belgium on 31 March 2025, wherever they live: 4,133,126. With the job step on, ours are residents only, averaged over 2025's four quarter ends: 4,023,740.5. So expect a ratio near 0.97."` Otherwise nothing changes.

## 11. The marks

**Fixed in advance. Don't loosen, round or drop one.** "Points" are percentage points.

| Mark | Passes if | If it misses |
|---|---|---|
| A. Each cell, before calibration | The miss is at most the weight of the cell's heaviest person | Stop: a fault in the code |
| B. After calibration | Employees within 2% for the country, 3% for each region, 2% for each sex | Report. The next version may fit three regional rows |
| C. After calibration, each of the 12 age bands, both sexes together, and 65 and over together | Within 5% | Report |
| D. The last resort among people with a job | At most 2% overall and 10% in any cell, at both sets of weights | Report: the classes need another look |
| E. Pay together with unemployment benefit, or that benefit with a pension | Nobody | Stop. `not measured` until those steps exist |
| F. Every US dollar doubled | Same people with jobs, same euros | Stop. This is a test, not a report line |
| G. Lone against partnered mothers, 25 to 49, 2024 and 2025 households | The gap in the share who work is within 7 points of Belgium's **-14.5** (67.0% and 81.5%) | The step isn't ready for a full-size run: mothers need rates of their own first |
| H. People of 18 to 59 in homes where nobody works | No limit. Print it beside **10.8%**, and say that the model's "works" is narrower than the survey's | None |
| I. Employees at EUR 200 a day or more | Men within 5 points of **34.7%**, women within 5 points of **34.1%** | The next version ranks pay within each sex. Mark I then stops being a test. J remains |
| J. The same share by age | Within 5 points: under 30 **8.3%**, 30 to 49 **36.5%**, 50 to 64 **47.9%** | Report |

**Weights.** A uses starting weights. D uses both. B, C, G, H, I, J, the comparison with the random control and items 5 to 8 of the report use calibrated weights. Also print G to J at starting weights, without a verdict.

**The rule must beat the random control on G, I and J.** For each of the three, take the largest distance from the published figures, in points: the main run's must be smaller than the `random_in_cell` run's. If `merged_classes` gives the same G, I and J as the main run, to 0.1 point, say that the order adds nothing we can measure.

Sources: B and C, ONSS table 6, average of the four quarter ends of 2025. G, Eurostat `lfst_hheredty`, 2025. H, Eurostat `lfsi_jhh_a`, 2025. I and J, ONSS table 17, 31 March 2025, employees with a known daily pay class.

Limits of the count, to say in the report: ONSS's employees don't include people who work across the border, staff of international bodies or students with a student contract. Employees with an unknown address are left out too. Residents are counted on 1 January 2025 and employees over the year.

## 12. What must not move, and how to show it

Your change touches no packaged source. So no country's kernel hash, graph key or golden file can move.

```bash
BASE=$(cat /tmp/be-jobs-base)
MOVED=(':(glob)packages/*/src/**' ':(glob)packages/*/tests/golden/**' ':(glob)packages/*/tests/fixtures/**' docs)
# 0. This must list #2337's and #2349's files. It proves that the command sees changes.
git diff --stat origin/main "$BASE" -- "${MOVED[@]}"
# 1. No packaged source, golden file or fixture changed. Both must print nothing.
git diff --exit-code "$BASE" -- "${MOVED[@]}"
git status --porcelain -- "${MOVED[@]}"
# 2. The builders still write exactly the packaged files.
uv run python -m tools.build_be_transport_graph --check
uv run python -m tools.build_nz_transport_graph --check
# 3. Which files did change: only those in section 4.
git diff --stat "$BASE"
```

- Keep the `:(glob)` spelling. Without it, git finds nothing and the check passes.
- If you merge `main` later, make a new base: `git switch --detach origin/main`, merge whichever of the two branches isn't on `main` yet, write down that commit, and go back to your branch. **Never use a commit that holds your own changes as the base:** the check would always pass. Once both are on `main`, the base is `origin/main` and step 0 prints nothing.
- You can't run `GEN --check`: it needs Belgium's feed. Say so in the pull request.
- #2337 itself moves the graph keys of Belgium and New Zealand. That is its change, not yours.
- GitHub's UK and US tests must be green too, because #2337 and #2349 change shared code.

## 13. What turns it on

**A later pull request does this. Do none of it now.**

1. #2337, #2349, chronicle#514 and your pull request are merged.
2. Repin Belgium's feed to a Chronicle commit with both fact packages: `uv run python -m tools.generate_be_target_references --artifact <folder> --pin-feed <commit>`. Then `GEN` writes the 360 rows by itself.
3. **If the repin comes before the switch,** the rows arrive parked. Each then needs an entry in `B/be/reference_selection.json`, under `precal_references`, in row order: `{"name": <row name>, "activation_status": "requires_job_step_release", "reason": <the row's parking_reason>}`. If both are one change, write none.
4. In `GEN`, set `JOB_STATUS = "active"` and `JOB_DECISION = "session_reviewed_pr<N>"`, where `<N>` is the pull request in which the rows were reviewed. Change `transport.quantile_map@2` to `@3` in the description of `earnings_bands_document`. Run `GEN` again.
5. Set `B/be/donor_profile.json` to version 4 with `"weeks_looking_not_asked": "read_zero"`, unless another Belgian step has done it. Update `test_create_selects_the_adopted_be_mc8_donor_profile` in `T/test_be_create_inputs.py`.
6. Run `BUILDER`. Update `GOLDEN`.
7. Turn `test_the_packaged_step_is_off` round, and update the tests that pin the rows:
   - in `T/test_be_target_references.py`: `test_counts_by_family_and_reference_set` (956 rows before calibration, 930 of them active), `test_only_the_decided_contracts_are_active`, `test_undecided_rows_say_who_decides_them` and `test_reference_selection_exempts_all_parked_rows`;
   - the pins of the feed's identity next to the copied facts in `F/`;
   - the node counts in `T/test_be_work_income.py` and `T/test_be_pay_map.py`;
   - `F/be_decided_rows.json`: 14 new groups, each with one period and one purpose: 12 for employees (4 quarters x 3 member counts) and 2 for residents. Each needs a recorded decision and an independent review. Don't make the list with a script that reads those rows;
   - in `T/test_be_decided_rows.py`: `_PERMITTED`, `test_packaged_records_hold_up`, and the counts 594 (it becomes 954) and 593 (it becomes 953). `_group` must also take a contract: it unpacks exactly one group, and the new ones share their file and card row BE-MC3 with the pay group.

## 14. What the builder must not decide

If something can't be built as written, leave that point, build the rest, and write the problem at the top of the pull request. Don't change:

- what is counted, the cells, the classes, their order, who is barred, the first age of 15, or the marks and their limits;
- that a cell which runs out stops the build: no spare class, no smaller rate;
- that somebody who loses pay keeps their hours and self-employment income;
- that nothing is fitted to these counts: no row in `target_references.json`, no column in `be.targets.problem` or `B/be/calibration_bindings.json`;
- whether the step is on, the feed's pin, or Belgium's donor profile;
- anything in `B/transport/` or `packages/microcosm-frame`.

Build nothing for later steps: ranking pay within each sex, rates for mothers, weeks worked, a draw for self-employment, pensions and unemployment. The last two will read `has_belgian_job`.

## 15. The pull request

The description says briefly what the step does, and that it is off; that the branch contains #2337 and #2349 and must merge after both; that all facts in the tests are made up; the output of section 12; the faults you tried, and which test caught each; the list of section 13; and what you didn't run.

Quote no figure from any Belgian build and none from the US donor file. Published figures need their source.
