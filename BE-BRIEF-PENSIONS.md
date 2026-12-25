# Build brief: who receives a Belgian state pension, and the income tax on it

Repository: `PolicyEngine/microcosm`. Read `docs/agent-guide.md` before the first change.

## 1. What to build

1. The Belgian file has no state pensions. In January 2025, 2,405,321 residents aged 60 and over were paid one (PensionStat).
2. This step says who receives one. Belgian counts set the number in each region, sex and age band. US records decide only who comes first in the queue, and the order of amounts. US dollars never become euros.
3. Pensioners get a Belgian amount, from amount bands for women and for men. The rules then charge contributions and income tax on it.
4. Later steps read only six "boundary" columns, so computed pensions can replace this stand-in one day. Nothing is exported.

**Build now, on made-up data:** kernels, declarations, nodes, two switches (both off), guards, report scripts and tests. While they are off, the packaged graph doesn't change by a byte. Section 12 lists what turns the step on later. That isn't yours to do.

| Short | Full |
|---|---|
| `B/` | `packages/microcosm-build/src/microcosm/build/` |
| `F/` | `packages/microcosm-frame/src/microcosm/frame/` |
| `T/` | `packages/microcosm-build/tests/engine_free/shared/` |
| BUILDER | `tools/build_be_transport_graph.py` |
| GEN | `tools/generate_be_target_references.py` |
| P | `be/statutes/income_tax/individual/pensioner_pit_oracle_pipeline.yaml` in rulespec-be at `632e1da1`, sha256 `0ddb549dc8e9bdbd842be392002a976753874dd702550e70b7f51507dc2abd58` |
| S | `be/statutes/income_tax/individual/self_employed_oracle_pipeline.yaml`, today's income tax file, binding `individual_income_tax` |
| `P_x`, `R_x` | The rule names `belgium_pit_pensioner_x` and `belgium_pit_replacement_x`. Write them out in code |
| SHARE | `P_article_153_tax_share_attributable_to_pension_income` |
| `RECEIPT`, `SECONDARY`, `PENSION_AGE`, `REFERENCE_PAY`, `NONFARM`, `FARM`, `JOB_FLAG` | Constants in BUILDER |

**Sources of the figures here.** PensionStat (Federal Pensions Service and Sigedis), January 2025, CC0. Statbel, CC BY 4.0. Eurostat, reuse with credit. National Bank of Belgium (NBB.Stat), non-commercial reuse with credit. Name the source wherever you use a figure. **The amount bands in this brief are made up.** Type no other band counts, in code, tests or text: the real ones come from Chronicle in a later change.

## 2. Starting branch

Start from branch `be-jobs` (pull request #2377, in progress), or from `main` once it has merged. Names were checked at its commit `2d3932d7dae2320ef651e81a9861e75c6c540c0d`. If one has moved, search for it. The branch holds `takeup.assign_ordered@1` (`B/transport/ordered_take_up.py`), donor profile version 4 and the job step, switched off. Follow the job step's shape throughout.

- BUILDER: `jobs_step_released`, `jobs_nodes`, `check_jobs_nodes`, `job_cells`, `job_assignment`, `job_row_selectors`, `check_job_rows`, `check_job_profile`.
- GEN: `job_references`, `_job_row`, `_job_residents`, `job_employees_name`, `job_residents_name`.
- Tests: `_fact`, `activate`, `jobs_on_documents` and `turn_jobs_on` in `test_support/microcosm_build/be_jobs_on.py`; `_compose`, `_run` and `surface` in `T/test_be_jobs.py`.

- **Write down the commit you start from.** It is `BASE` in section 9.
- Branch name: `be-pension-step`. Open a draft pull request at the first commit that changes behaviour, with `be-jobs` as its base while that is open.

**Two checks of the job step would refuse this one.** Change them in `check_jobs_nodes`:

- It refuses every `transport.quantile_map@` kernel except `@3`. Apply that rule to `be.earnings.map` and to any map that isn't `be.pensions.map`. `check_pension_nodes` holds `be.pensions.map` to `@1`. Keep `test_the_pay_map_follows_the_same_switch` unchanged.
- It compares the streams of the receipt programs and of `takeup.assign_ordered@1`. Add the `stream` of `takeup.draw@1`. Run this comparison with the pension step on, too.

## 3. Files, in order

1. `B/transport/pension_kernels.py` (new): three small kernels. A new file, because code added to an existing one would move other countries' kernel hashes.
2. `B/transport/registry.py` and `compose.py`: register them in `register_transport_population_kernels` and add them to `SKELETON_KERNELS`.
3. `tools/be_legal_pensions.json` (new): the parked declarations (section 6).
4. GEN: functions for the 72 rate rows and 98 band rows (section 7).
5. BUILDER: nodes, merge function, switches, guards (sections 5 to 8).
6. `test_support/microcosm_build/be_pensions_on.py` (new): turns the step on in memory with made-up facts, for who alone and for both switches. Start from `jobs_on_documents()`.
7. `tools/check_be_pension_counts.py` and `tools/report_be_pensions.py` (new, section 11).
8. New in `T/`: `test_pension_kernels.py`, `test_be_pensions.py`, `test_be_pension_tax.py`, `test_be_pension_reports.py`. Extend `test_transport_population_kernels.py` and `test_transport_binding_rule.py`.
9. `changelog.d/`: one entry each for the kernels, who, and amounts with tax.

Nothing under `B/be/` changes.

## 4. Three new kernels

Copy the shape of `B/transport/positive_flags.py`. List every module the code calls in `_modules`. Error messages name columns and row counts, never amounts or person ids.

**`takeup.draw@1`.** Params: `seed_column`, `stream`, `seed` (integer), `output`.

- Output: `derive_take_up_draws(values, receipt_draw_key(stream, str(seed)))`, float64 in [0, 1). Copy the imports and `Capabilities` from `ordered_take_up.py`.
- Refuse a missing seed, a rewrite, or any other column.
- Don't reuse the choice's own draw for the amount order: it picks people with low draws, so they would all get low pensions.

**`measure.prorate@1`** works out the part of the tax that falls on the pension, because `transport.group_columns@1` can't multiply or divide. Params: `entity`, `amount`, `numerator`, `denominator`, `output`.

- Output: `amount * numerator / denominator`, and 0 where the denominator is 0 or less.
- Refuse a missing, non-finite or negative amount or numerator, and a numerator above the denominator by more than one part in 10^9.

**`pensions.boundary@1`** writes and checks the six boundary columns (section 5.3). Params: `declaration` (canonical JSON) and `declaration_sha256`. A declaration is one of two stages:

- **Receipt.** Fields: `stage`, `flag`, `record`, `record_values`, `age`, `minimum_age` (60), `groups`, `outputs`.
- **Amount.** Fields: `stage`, `monthly_euros`, `order_is_us`, `annual_factor` (a decimal string, `"12.2198"`), `groups`, `outputs`. It also reads the receipt stage's three columns and age.

| Output | Rule |
|---|---|
| `receives_legal_pension` | The stand-in flag |
| `legal_pension_receipt_source` | `none` if not flagged. `us_record` if flagged with a record in `record_values` (`retirement`, `survivor`, `no_reason`). Else `belgian_rate_fill` |
| `legal_pension_type` | `none` if not flagged, else `not_known` |
| `legal_pension_gross_monthly_cents` | Euros a month to cents, rounded half to even, int64. 0 without a pension |
| `legal_pension_gross_annual_cents` | Monthly **cents** times the factor, in exact arithmetic (`Fraction`), rounded half to even |
| `legal_pension_amount_source` | `none`; `belgian_bands_us_order` where `order_is_us` is true; else `belgian_bands_random_order` |

**Groups** are people whose pension is computed another way. Each stage has its own list, empty in this step. A row is `{name, member_column, supplies}`, where `supplies` maps a boundary column to an input column. The kernel replaces the members' stand-in values and sets that stage's source to `computed`.

- In the receipt stage `supplies` must name the flag; in the amount stage, **both** cents columns. Either may add the type. Any other set is refused.
- Only a group may change the type in the amount stage. With no groups, the amount node doesn't own that column.
- A computed person's annual cents need not equal monthly cents times the factor, but must be above zero exactly when monthly cents are.

**The kernel stops if:**

- the flag and a positive monthly amount disagree, in either direction
- a `none` label disagrees with the flag, for receipt source, type or amount source
- a stand-in source appears on someone under 60
- a group member has a missing value in a supplied column, or two groups share a member
- receipt is `computed` and the amount is a stand-in (receipt `us_record` with amount `computed` is allowed)

The receipt records rows per source and type, and no amounts.

## 5. Nodes

### 5.1 Who: on `be.central`, right after `be.jobs.choose`

| Node | Kernel | Reads (person) | Writes |
|---|---|---|---|
| `be.pensions.pool` | `transport.group_columns@1` | `age`, `us_pension_record`, `labour_force_status`, `has_belgian_job` | `pension_standin_class` (int64) |
| `be.pensions.choose` | `takeup.assign_ordered@1`, artifact `surface` from `be.facts.precal` | `age`, `sex`, `region_nuts1`, `take_up_seed`, `pension_standin_class` | `pension_standin` (bool), `pension_standin_class_used` (int64) |
| `be.pensions.draw` | `takeup.draw@1` | `take_up_seed` | `pension_standin_draw` |
| `be.pensions.order` | `transport.group_columns@1` | `pension_standin`, `us_pension_record`, `us_pension_rank`, `pension_standin_draw` | `pension_order_is_us` (bool), `pension_standin_order` (float64) |
| `be.pensions.receipt` | `pensions.boundary@1` | `pension_standin`, `us_pension_record`, `age` | `receives_legal_pension`, `legal_pension_receipt_source`, `legal_pension_type` |

**Two inputs don't exist yet.** A later donor profile writes them. Tests make them up:

- `us_pension_record`, text: `none`, `retirement`, `survivor`, `dependent` or `no_reason`.
- `us_pension_rank`, 0 to 1: a person's place among records of the same sex and age band. A higher rank is a higher amount; 0 means no record.

Use `person_columns_node(..., population="be.central")` for the two `group_columns` nodes.

**`be.pensions.pool`.** `record` means that `us_pension_record` is `retirement`, `survivor` or `no_reason`; `job` is `has_belgian_job`; `employed` means that `labour_force_status` is `employed`. The grammar has no `not` and no "less than": write `["eq", x, false]` and `["le", age, 59]`.

| Age | Code | Who |
|---|---|---|
| Under 60 | 0 | Everyone. Not eligible |
| 60 to 64 | 99 | **Barred,** tested first: `labour_force_status` is `disabled`; or the record is `dependent`; or it is `no_reason` and age is 60 or 61 |
| 60 to 64 | 11, 12 | No job, not employed: with a record, without |
| 60 to 64 | 13, 14 | No job, employed: with a record, without |
| 60 to 64 | 15, 16 | Job: with a record, without |
| 65 and over | 1, 2, 3 | With a record; the record is `none`, working or not; it is `dependent`. Nobody is barred |

US disability benefit isn't used.

**`be.pensions.choose`** takes the params `assignment` (canonical JSON) and `assignment_sha256`, the SHA-256 of that text:

```
seed_column "take_up_seed", seed 0, stream "be:legal_pensions:v1"
class_column "pension_standin_class", classes [1,2,3,11,12,13,14,15,16], barred_class 99
input_domains: as in job_assignment()
eligible: [predicate("age","ge",60)]
mode "ordered"
outputs {"flag":"pension_standin","class":"pension_standin_class_used"}
cells: for region in REGIONS; sex in female, male; band in 60_64 ... 80_84, 85_plus:
  name        "{region.lower()}__{sex}__{band}"
  predicates  region_nuts1 eq, sex eq, age ge lower, age lt upper (no upper for 85_plus)
  numerator   [pensioners_name(region, sex, band)]
  denominator [pension_residents_name(region, sex, band)]
```

The kernel takes the **mean** of each list, so each list holds exactly one row. It refuses two rows with different units: both must carry `count`.

**`be.pensions.order`:**

```
pension_order_is_us = and(pension_standin, record, us_pension_rank > 0)
pension_standin_order = where(pension_standin,
    where(pension_order_is_us, us_pension_rank, where(draw > 0, draw, 1e-12)), 0.0)
```

The draw node's stream is `be:legal_pension_order:v1`. No two nodes may share a stream name: they would get the same numbers.

### 5.2 Amounts and tax: on `be.family_benefits`, after `be.money.normalize` and the pay nodes, in this order

| Node | Kernel | Does |
|---|---|---|
| `be.pensions.map` | `transport.quantile_map@1`, artifact `surface` from `be.facts.precal` | Rewrites `pension_standin_order` from a place in the order to euros a month |
| `be.pensions.amount` | `pensions.boundary@1` | Writes the two cents columns and `legal_pension_amount_source` |
| `be.pension_tax.gross`, `be.pension_tax.legal` | `measure.combine@1` | One component, `legal_pension_gross_annual_cents`, sign 1, no add-backs, floor 0, scale 100. The `unit` outputs are euros: `P_annual_gross_pension` and `P_annual_legal_pension`. Give the other outputs staging names |
| `be.work.flags` | (extended) | Also `P_has_reached_legal_retirement_age`, equal to `PENSION_AGE`, and `has_self_employment_income`: `NONFARM` or `FARM` isn't zero, a loss included |
| `be.work.rate_bands`, `be.work.rates` | (extended) | Also `P_communal_additional_tax_rate`, the combined rate |
| `be.rules.pensioner_tax_before_reductions` | `simulate.rules_by_ref@1` | Run 1 (section 6.2) |
| `be.pension_tax.share` | `measure.prorate@1` | Writes SHARE = tax × net pension ÷ taxable income, all three from run 1 |
| `be.rules.pensioner_tax` | `simulate.rules_by_ref@1` | Run 2 |
| `be.income_tax.total` | `transport.group_columns@1` | Writes `individual_income_tax_total` and `income_tax_file` (`S` or `P`) |

**`be.pensions.map` params:** `entity` person; `column` `pension_standin_order`; `component_column` `sex`; `bands` = `{"components":[{"value":"female","bands":[…49]},{"value":"male","bands":[…49]}]}`; `bands_sha256`; `interpolation` = `{"method":"pareto","alpha":…}`, from the parked file. Slice `sex` too.

- **Use `@1`.** `@2` refuses bands by component and a literal alpha, and `@3` runs through `@2`.

**The combined rate is a workaround for a fault in P.** P adds no regional tax, and takes communal tax on the State's part alone. The law takes it on State plus regional tax. So give P's communal input `(1 + regional) * (1 + communal) - 1`, worked out in Python as literal bands beside the two existing sets in `rate_nodes`. The agglomeration rate input stays 0.

- Then `P_local_additional_tax` holds regional **and** communal tax. Never report it as communal tax.
- Call it a workaround in the binding's notes. Don't bind `regional_surcharge.yaml`.
- **With a corrected P, this would count the regional tax twice.** `merge_legal_pensions` must refuse a P whose sha256 isn't section 1's, with a message that names the workaround.

**The total.** `tax_S` is `belgium_pit_self_employment_federal_regional_and_local_tax_before_withholding`; `tax_P` is `P_federal_and_local_tax_before_withholding`; `profit` is `has_self_employment_income`. The total node must not read money itself.

```
where(receives_legal_pension,
      where(profit, larger of tax_P and tax_S, tax_P),
      tax_S)
```

- `income_tax_file` names the file whose total was taken; if the two are equal, `P`.
- Never add the two totals: pay would be taxed twice. Taking the larger stops one euro of profit from removing all tax on the pension.
- `max` in this kernel works across a group. For two columns use `["where", ["ge", a, b], a, b]`.

### 5.3 The six boundary columns

They are on the person and cover January 2025's pensioners only. Amounts are gross, all schemes, without holiday pay, and for all twelve months: P divides the year by 12 before it tests the contribution thresholds, so it can't take a part year.

- Allowed types: `none`, `retirement`, `survivor`, `retirement_and_survivor`, `not_known`. Both source columns also allow `computed`.
- Nothing after the boundary may read any other pension column.
- Keep these and the staging columns out of `F/concepts.py`: the money rules would refuse them there.
- Reserved names, not to be created: scheme, household or single rate, start month, days worked, days credited, holiday pay.
- **Don't compute a pension from `be/regulations/pensions/workers/retirement_and_survivor.yaml`.** Its minimum per career year isn't indexed, its cap cuts normal pensions, and it has no guaranteed minimum. No group may use it until that is fixed.

**Unemployment.** A person with a pension gets no unemployment benefit. If your base has an unemployment pool node, make its class expression treat `receives_legal_pension` as "not eligible".

## 6. The parked declarations: `tools/be_legal_pensions.json`

Packaged bindings must run, so these can't sit in `B/be/` while the step is off. Follow `tools/be_work_income.json` and `merge_work_income` in BUILDER at commit `57dd330f94c21721227756ac6090638a057abd46`. Write `merge_legal_pensions` the same way. **No fact keys and no record-set names in this file:** the builder refuses them before calibration.

### 6.1 Constants, each with its source

| Name | Value | Source |
|---|---|---|
| Share of bands under €1,000 removed, women, men | null | Set later from the real bands. Tests pass made-up values |
| Tail exponent | null | The same |
| Stretch for people with a civil-service pension, women, men | 1.882, 1.762 | Ours, from PensionStat's averages: women 3,050.45 ÷ 1,621.00; men 3,548.76 ÷ 2,014.04 |
| January to year | 12.2198 | 1 + 11 × 1.7410 ÷ 1.7069, the index rise of February 2025 |
| Groups, receipt and amount | `[]`, `[]` | Nobody has a computed pension yet |
| `holiday_pay_2025` | null | No figure yet. Section 8.1 |

### 6.2 One tax binding, run by two nodes

**Bind file P once,** as `pensioner_tax`, with eight variables. `build_transport_registry` refuses a second binding ("repeats an engine reference"). Two nodes may share one, and the kernel takes each node's own `variables`.

Copy the other fields from `individual_income_tax`, and write new `notes`. Set `root_input_count` to 99: every root input of the module, Family included, as `test_be_axiom_input_closure.py` counts it. Add a field `runs` to the parked file: binding id to an ordered list of `{node, variables, left_out_inputs}`.

| Node | Variables | Left out |
|---|---|---|
| `be.rules.pensioner_tax_before_reductions` (run 1) | `P_tax_after_tax_free_amount`, `P_net_pension`, `P_taxable_income`, `P_annual_social_withholding` | SHARE |
| `be.rules.pensioner_tax` (run 2) | `P_replacement_reduction_after_limits`, `P_reduced_state_tax_after_autonomy_factor`, `P_local_additional_tax`, `P_federal_and_local_tax_before_withholding` | None |

- **Run 1 should work without SHARE.** The engine fails on a missing input only when a requested output reaches it (`engine_optional_evidence` in `B/be/axiom_input_closure.json`), and none of run 1's four outputs does. Section 10 tests it.
- **Don't bind** `belgium_pit_selected_replacement_income_reduction_after_phaseouts`. It applies the wrong phase-out to the additional credit.

### 6.3 Closure entries for P: 86

P has 75 Person, 11 Household and 13 Family root inputs. Its surface is already in `packages/microcosm-frame/tests/fixtures/axiom_input_surfaces/be.json`.

| Count | Encoded by | Which |
|---:|---|---|
| 5 | `graph_node` | `P_annual_gross_pension` (`be.pension_tax.gross`), `P_annual_legal_pension` (`be.pension_tax.legal`), `P_has_reached_legal_retirement_age` (`be.work.flags`), `P_communal_additional_tax_rate` (`be.work.rates`), SHARE (`be.pension_tax.share`) |
| 4 | `concept_binding` | `belgium_pit_article_132_child_count`, `belgium_pit_article_23_worker_remuneration`, `belgium_pit_taxpayer_disability_count`, `REFERENCE_PAY` |
| 13 | default | Every other Person input that P shares with S. Copy value, type and citation. **New reason:** "None of the pensioner file's bound outputs reads it." |
| 12 | default | P's own, listed below |
| 41 | default | By the rule below. Reason: only rules in `tax_reductions_and_credits.yaml` read them, and P imports only parameters from that file |
| 11 | default | Household. Copy from S |

**P's own 12.** Run 2 reads them, so each reason must say why the value is right.

| Value | Inputs | Why |
|---|---|---|
| false | `P_beneficiary_has_family_charge` | Not known. Contributions are slightly too high for some couples |
| false | `P_receives_survivor_pension_or_transition_allowance` | The type is `not_known`. It taxes working widows too much (section 11.3) |
| 0.0 | `P_agglomeration_additional_tax_rate` | The Brussels agglomeration's rate is 0 for income year 2025. Copy reason and citation from S's `belgium_pit_self_employment_agglomeration_additional_tax_rate` |
| false | `R_article_151_older_unemployed_with_seniority_supplement` | Nobody in this graph has unemployment, sickness or invalidity benefit |
| 0.0 | `R_annual_gross_unemployment_benefit`, `R_annual_gross_sickness_benefit`, `R_annual_gross_invalidity_benefit`, `R_annual_invalidity_social_withholding`, `R_article_153_tax_share_attributable_to_unemployment_benefits`, `R_article_153_tax_share_attributable_to_sickness_invalidity_indemnities`, `R_article_154_first_twelve_month_maximum_unemployment_benefit` | The same |
| 0.90 | `R_article_154_mixed_replacement_excess_rate` | Article 154. It matters only with unemployment benefit |

**The 41, by rule:** every Person input of P in the surface file that S's closure doesn't have and whose name starts with `belgium_pit_article_`. Assert that there are 41. Value by name: `*_conditions_met`, `*_eligibility_met`, `*_claimed`, `*_ceded_before_60_months`, `*_uses_higher_*`, `*_is_*`, `*_older_unemployed_*` are false (bool). `*_days` and `*_full_months` are 0 (int). The rest are 0.0 (float).

**Citations.** Every default has `new_default` true. Reasons need more than 40 characters and citations more than 20.

- P's own 12: the law and article in the `source` line of the rule that reads the input. Family charge: article 68 of the law of 30 March 1994 and article 191 of the health insurance law of 14 July 1994.
- The 41: the article of the Income Tax Code 1992 in the input's name. `14531` is 145/31, and `1457` is 145/7.

**The 13 Family inputs stay open.** Belgium's graph has no Family entity, and a closure entry would fail the gate as unexpected. The engine-free test must expect exactly these 13 as `unmapped_entity`, for P's binding only, with the names written out. They start with `belgium_complementary_pension_` (1), `belgium_pension_solidarity_` (6) and `belgium_rd33_` (6).

### 6.4 Mapping edits

`F/adapters/axiom_concept_mappings/be.json` changes only when amounts and tax are on. Hold the edits in the parked file as `mapping_bindings` and `mapping_removals`.

- **Remove** P's two Family bindings, `belgium_pension_solidarity_monthly_gross_complementary_pensions` and `belgium_pension_solidarity_monthly_gross_legal_pensions`. `InputClosure.check` refuses an input that is bound but not closed.
- **Add** a Person binding on P for `REFERENCE_PAY`, copied from S's: `employment_income`, scale 1.1601963409192324. `reference_pay_mapping` updates every binding with that name.
- **Keep** P's gross and legal pension bindings. They read `public_pension_income`, which transport drops. The `graph_node` entry takes their place.

## 7. The reference rows

GEN's new functions run only on made-up facts here. Don't call them from `build_reference_documents`, and don't regenerate the packaged rows. Build the facts with `_fact` in `be_jobs_on.py`, and compile them as `_compile` in `T/test_be_pay_map.py` does.

Put every dimension value of PensionStat and every new `sfpd.*` value in a named constant with the comment `not checked against the feed`. GEN's `PENSION_COHORT` shows the style of the `sfpd.*` labels. Refuse with a clear message when no fact matches.

### 7.1 Rate rows: 72

`pension_rate_references(inventory)` returns 36 pensioner rows and 36 population rows. All have `entity` person, `measure` `people`, `reference_set` `precal`, metadata `precal_use` `pension_receipt_rate`, `period_match_policy` `exact`. Copy the other fields from `job_references`, with labels of this step's own. Name the rows as `job_employees_name` does: contract, region in lower case, sex, band. The contracts are `pensionstat_legal_pensioners` and `statbel_residents_by_region_sex_pension_age`.

**Pensioners.** Chronicle package `packages/sfpd/legal_pension_caseload_2025` (PensionStat). Record set `pensionstat.2025.gepensioneerden`, measure count.

- Dimensions, each with prefix `pensionstat.`: `pensioentype` (RP, OP, RP_OP), `geslacht` (V, M), `burgerlijke_staat`, `nationaliteit`, `woonplaats` (BRU, VLA, WAL, BUI), `leeftijdsklasse` (`b) 60-64` … `g) 85-89`, `h) >=90`), `stelsel`.
- V is women and M is men. BRU is BE1, VLA is BE2 and WAL is BE3.
- One row for each region, sex and band: `sum` over type, marital status, nationality and scheme. Band `85_plus` is `g)` plus `h)`. `BUI` (abroad) is never read.
- **Not every combination is published.** `_member_selector` refuses a roster product larger than its members, so write a helper that lists each dimension's values and sets `expected_member_count` to the number of published cells, which the compiler accepts. Check that the selector matches exactly its members and no other fact.

**Population.** Statbel, 1 January 2025, one `identity` row per cell: the record set `statbel.population_structure.cy2025.people.by_nuts1_age_sex_60_plus` and the dimensions `person.sex` and `person.age_band` that `_job_residents` reads. Both steps may read one fact.

In BUILDER, `check_pension_rows` checks that each of the 72 rows reads its own cell, whole and once, as `check_job_rows` does.

**Counts for the made-up facts:** published cells; pensioners / residents. Spread each pensioner count over that many cells.

| | 60-64 | 65-69 | 70-74 | 75-79 | 80-84 | 85+ |
|---|---|---|---|---|---|---|
| Women, BE1 | 75; 3,901 / 30,904 | 102; 19,841 / 25,537 | 98; 16,985 / 21,692 | 99; 14,688 / 18,641 | 91; 10,342 / 13,094 | 177; 14,750 / 17,248 |
| Women, BE2 | 95; 73,250 / 234,556 | 114; 186,282 / 211,277 | 111; 151,453 / 180,419 | 109; 126,981 / 157,892 | 100; 89,511 / 111,105 | 194; 130,718 / 147,217 |
| Women, BE3 | 94; 32,976 / 124,352 | 112; 100,630 / 115,063 | 111; 85,596 / 100,613 | 106; 73,537 / 86,741 | 98; 44,368 / 51,859 | 196; 61,566 / 67,576 |
| Men, BE1 | 63; 2,893 / 30,453 | 83; 19,391 / 22,302 | 85; 15,299 / 17,182 | 84; 11,625 / 13,054 | 81; 7,515 / 8,449 | 128; 7,209 / 8,018 |
| Men, BE2 | 90; 85,982 / 235,858 | 102; 199,543 / 205,658 | 97; 164,994 / 168,718 | 102; 135,381 / 138,632 | 91; 84,810 / 86,797 | 160; 82,798 / 84,054 |
| Men, BE3 | 89; 34,505 / 119,487 | 96; 100,101 / 104,231 | 100; 83,393 / 86,230 | 97; 66,459 / 68,528 | 92; 34,284 / 35,388 | 156; 31,764 / 32,557 |

Sources: pensioners from PensionStat, residents of Belgium, January 2025, summed by us from its published cells (3,878 cells, 2,405,321 people); residents from Eurostat `demo_r_pjangrp3`, 1 January 2025.

### 7.2 Amount rows: 98

`pension_band_references(inventory, removed, stretch, tail)` returns 49 rows per sex: 48 bands of €125 from 0 to 6,000, then 6,000 and over. When the step goes on, they replace today's 26 parked rows. Name: `sfpd_legal_pension_band__{sex}_{lower}_{upper}`. `precal_use` stays `quantile_surface:legal_pensions`.

**Source facts.** Amount bands by sex for three careers: employee only, self-employed only, and both. Each has 26 bands, €125 wide, the last open from 3,125: the bands that GEN's `_pension_bands` already reads for all careers together. Find the three groups by their `sfpd.career`, `sfpd.sex` and `sfpd.pension_category`.

**Rule,** for one sex, with source bands b = 0 … 25, `n[b]` the three careers added up, and target bands j = 0 … 48:

```
keep[b] = 1 - removed share, if b < 8 (under EUR 1,000); else 1
T       = sum(keep[b] * n[b])
over(b, j, k) = share of source band b that falls in target band j, after multiplying b's edges by k:
                uniform inside a closed band; Pareto with the tail exponent above k * 3125 for b = 25
weight[j][b] = keep[b] / T * (N_without * over(b, j, 1) + N_with * over(b, j, stretch))
value[j]     = sum over b of weight[j][b] * n[b]
```

`N_without` and `N_with` count residents from 60 without and with a civil-service pension. They come from PensionStat's `stelsel` cells in the inventory. Put the arithmetic in its own function, which takes them as numbers.

**Made-up bands for the tests.** Split each `n[b]` over the careers as 60%, 10% and 30%. `_fact` writes no band bounds: add them where `_pension_bands` reads them.

| | Women | Men |
|---|---:|---:|
| `n[b]`, made up | 1,000 × (b + 1) | 1,000 × (26 − b) |
| Removed share; stretch; tail exponent, made up | 0.25; 1.5; 10 | 0.5; 1.25; 10 |
| `N_without`; `N_with`, made up | 300,000; 100,000 | 200,000; 50,000 |
| T | 342,000 | 261,000 |
| Sum of the 49 values | 400,000 | 250,000 |
| `value[7]`, `value[8]` | 6,067.25; 8,771.93 | 8,850.57; 15,306.51 |
| `value[48]` | 677.44 | 3.75 |
| Average with band midpoints (open band: 6,000 × 10 ÷ 9) | 2,483.13 | 1,389.98 |

**As rows.** `linear_combination`, one operand per source fact: career × band, with its `aggregate_fact_key` pinned and weight `weight[j][b]` rounded to 8 places. Drop zero weights. Where a source band reaches one target band by both routes, add the two weights: the compiler refuses a repeated fact. Each row has three to nine operands. `_mixed_rows` shows the format. Each row's unit is `count`: the map refuses any other. With the step on, the file's `allowed_value_operations` needs `linear_combination`, and `_partition_total` returns nothing for the new rows.

**One alternative, for the report only,** because the stretch is the weakest assumption. A function in `tools/report_be_pensions.py` takes, for each region, sex and age cell, the number of pensioners with a civil-service pension and their average amount, as numbers. It puts all of them in the band that holds their average, and spreads `N_without` as before. It returns 49 values per sex, never rows, and prints how far the 10th, 50th and 90th percentiles move. Test, with the made-up women: 40,000 people averaging 2,950 and 60,000 averaging 3,050 give `value[23]` 61,052.63 and `value[24]` 81,929.82.

## 8. Switches and guards

### 8.1 Two switches, read from the rows

Model both on `jobs_step_released`: every row must state its `activation_status`. No rows, or all parked and exempt, or today's 26 parked rows, is off. A mix raises, as does any other row count.

| Function | Rows | On when | Comes with it |
|---|---|---|---|
| `pension_receipt_released` | 72, `pension_receipt_rate` | All active, none exempt | The nodes of 5.1; `RECEIPT` equal to `receives_legal_pension`; the texts of 8.3; the unemployment bar |
| `pension_amounts_released` | 98, `quantile_surface:legal_pensions` | All active, none exempt, receipt also on, no constant of 6.1 null, and holiday pay settled | The nodes of 5.2; the binding, closure and mapping edits; the new holdout measure. **Never amounts without tax** |

- **Both need the pay step and the job step on.** Otherwise the builder refuses.
- **`check_pension_profile`** refuses a `donor_profile.json` below version 5: no earlier one writes the two US columns. The test helper sets the number in memory and never runs `be.create`.
- **Holiday pay.** The amounts switch refuses while `holiday_pay_2025` is null. It also refuses a number: "No node adds holiday pay to the taxed pension yet". **Don't plan to add it to `be.pension_tax.gross`:** it is taxed but bears no contributions, and P would spread it over twelve months and charge them. The function takes `require_holiday_pay=True`. Only the test helper passes False, by patching the function; a test checks that `documents()` never does.

Add `pension_nodes(receipt, amounts)` and `check_pension_nodes`, modelled on `jobs_nodes` and `check_jobs_nodes`: the graph holds exactly the step's own nodes, or none.

### 8.2 Who may read what

**`PENSION_READERS`** (new) maps each pension column to the only nodes that may read or rewrite it. A new `check_pension_reads` applies it to inputs and rewrites, using `cells_read`.

| Column | Only readers |
|---|---|
| `us_pension_record` | `be.pensions.pool`, `.order`, `.receipt` |
| `us_pension_rank`, `pension_standin_draw` | `be.pensions.order` |
| `pension_standin_class` | `be.pensions.choose` |
| `pension_standin` | `be.pensions.order`, `.receipt` |
| `pension_order_is_us` | `be.pensions.amount` |
| `pension_standin_order` | `be.pensions.map`, `.amount` |
| `receives_legal_pension` | `be.pensions.amount`, `be.work.flags`, `be.income_tax.total`, an unemployment pool node |
| `legal_pension_receipt_source`, `legal_pension_type` | `be.pensions.amount` |
| `legal_pension_gross_annual_cents` | `be.pension_tax.gross`, `.legal` |
| `P_annual_gross_pension`, `P_annual_legal_pension` | The two pensioner tax runs, `be.evidence.input_closure` |
| SHARE | `be.rules.pensioner_tax`, `be.evidence.input_closure` |
| The step's other columns | None |

- **`NAMED_VARIABLE_READERS`** (new), by node id and exact variables: `be.pension_tax.share` reads run 1's `P_tax_after_tax_free_amount`, `P_net_pension` and `P_taxable_income`; `be.income_tax.total` reads the two totals. Every other reader stays refused. Treat `individual_income_tax_total` and `income_tax_file` as rule outputs too, so only `takeup.compare@1` reads them.
- **`validate_other_bindings`** says a binding "must run exactly once". Keep that for every binding without `runs`. With `runs`, each listed node runs exactly once, and no other node uses the binding. The runs' variables split the binding's, with no overlap and none missing. Each node reads all closed person inputs except those it leaves out. A left-out input must be closed, and a later run must read it. `work_rule_nodes` and `check_money_inputs` use the same list.
- **`GRAPH_NODE_DTYPES`**: add the five `graph_node` inputs. **`HOUSEHOLD_DEFAULT_PATHS`**: add P.

### 8.3 Smaller edits, all only when on

- `work_flags_node`: a third receipt setting, `boundary`, the main case. In `run_documents`, keep `no_pension_receipt`, and add `receipt_by_age` for the old main case, `all_past_pension_age`. Its docstring lists who reads the pre-calibration facts: add `be.pensions.choose`.
- A new run, `pension_credits_off`: `be.pension_tax.share` writes 0 for everyone. Tax mark 3 needs it.
- `pending_outputs`, the last line, which says that legal pensions aren't modelled: "Legal pensions are a stand-in ordered by US records, for test builds." With who alone, add "Their amounts and tax are off."
- The holdout row `eurostat_d51a_c1_individual_income_tax` measures S's total today. With tax on, it measures `individual_income_tax_total`. It stays held out.
- Reword the default reason for `belgium_self_employed_early_retirement_pension_suspended_for_income_ceiling`. This step creates early pensions.

**The boundary setting meets faults in the self-employed contribution rules** (`be/regulations/social_security/self_employed/contributions.yaml`), which read `RECEIPT` only past pension age. Don't correct them in BUILDER. Test the flags, and report the groups (section 11.2).

- **Under pension age, with a pension and a profit:** the rules charge the main tariff with its minimum, or the second-activity tariff with pay, as today. The law says 14.70%, and nothing under 3,763.51.
- **Past pension age, with a profit and no pension:** the rules now charge the main tariff with its minimum all year. Today's flag gives everyone past pension age 14.70%. The law had no minimum until the fourth quarter of 2025.
- **Past pension age, with a pension, a profit and pay:** 14.70% is right. The rules give it only because `SECONDARY` is false for them. **Keep that exception.**

## 9. What must not move, and how to check

No file of another country or in `B/be/`, no golden file, and no existing kernel's hash.

```
git diff --stat "$BASE" -- packages/microcosm-build/src/microcosm/build/{nz,uk,us,be,uk_runtime,us_runtime} packages/*/tests/golden
uv run python tools/build_be_transport_graph.py --check
uv run python tools/build_nz_transport_graph.py --check
uv run python tools/repin_us_spec_engine_contracts.py --check
uv run python tools/refresh_concept_coverage.py --engine axiom-be --engine axiom-nz --check
uv run ruff check . && uv run ruff format --check .
```

- The first command must print nothing. If you merge `be-jobs` or `main` later, make a new `BASE` that holds none of your own changes.
- Compare `implementation_hash()` of every transport kernel with `BASE`: three additions, no change. Never re-pin another country's file to make a check pass. GEN's own `--check` needs the feed, so you can't run it.

## 10. Tests, each with the fault it must catch

**Kernels.** The draw equals `derive_take_up_draws` on five known seeds, whatever the row order. Each boundary stop, broken one at a time. A group that supplies one cents column only. Stand-in and computed people mixed: people outside the group keep their amounts exactly. Half-cent cases, and the year worked out from cents, not euros. Prorate at a half, at a zero denominator and with the numerator above it.

**Who** (`T/test_be_pensions.py`, made-up people):

- The class table at ages 59, 60, 61, 62, 64 and 65, for every record value, job and status.
- A disabled person of 63 is never chosen, even when the cell runs short: the node stops.
- At 60 to 64, a widow of 62 with a record and no job comes first; a record holder with a job comes after everyone without a job. From 65, class 2 mixes workers and others at random.
- People of equal weight in all 36 cells go through the real pool and choose nodes. The test works out each expected number from 7.1's counts, not from the assignment or the receipt. Taken weight is within half of one person's weight. This catches several rows listed for a cell, and men given the women's rows.
- Pay and jobs are identical with the step on and off.
- With who on, `RECEIPT` equals `receives_legal_pension` for people of 63 and 70, with a pension and without. `SECONDARY` is false at 70 with a pension, a profit and pay. It is true in the same case at 63, and at 70 without the pension.
- The same people and order come out when US ranks are stretched but keep their order. By `calibration_ancestors`, the nodes of 5.1 run before calibration and no node of 5.2 does.

**Rows.** Each of the 72 gives its count in 7.1, with its number of members. One missing fact refuses. The made-up bands give 7.2's results. Mapped amounts on 10,000 made-up people reproduce the shares, for each sex apart, and a higher place in the order never gets a lower amount. Through the amount node that BUILDER writes, EUR 2,000.00 a month becomes 2,443,960 cents a year: a node that used 12, or euros for cents, fails.

**Tax** (`T/test_be_pension_tax.py`). Each person alone, in Antwerp (commune 11002, rate 7%). Start from `legal_pension_gross_annual_cents` (2,600,000 in case B) and run `be.pension_tax.gross` and `.legal`, both rule runs, the split and the total, with the rate that `be.work.rates` writes. "Reference" is the input `REFERENCE_PAY`: above EUR 39,257.76 a year it gives no work bonus. Allow EUR 0.05.

| Case (age, year's income) | Tax due, EUR | On the way |
|---|---:|---|
| A. 70, pension 18,000 | 0 | |
| B. 70, pension 26,000 | 2,622.56 | Contributions 923.00, taxable 25,077.00, credits 2,404.31. In Anderlecht (21001, also 7%) the tax is 2,609.45 |
| C. 70, pension 42,000 | 10,359.05 | Contributions 2,121.00, taxable 39,879.00, credits 1,648.70 |
| H. 70, pension 26,000, pay 12,000, reference 60,000 | 6,702.19 | Contributions on the pension 923.00, taxable 32,379.12, credits 1,691.38 |
| H2. H with reference 13,922.36, as the mapping gives | 6,500.48 | Work bonus 1,568.40, taxable 33,477.00, credits 1,603.81, work bonus credit 824.04 |
| I. 70, pension 1,000, pay 28,678.25, reference 60,000 | 2,871.11 | Taxable 20,000.00, tax after the exempt amount 2,824.50, credits 141.23 |
| J. 63, pension 15,000, pay 28,000, reference 60,000 | 8,056.76 | With the age flag on it would be 6,888.61 |

- We worked these out by hand from the rule files at `632e1da1`. **If the engine differs, don't change the expected figure:** stop the tax part and report both. H2 carries the credit fault of rulespec-be#162.
- **Case I shows why the split is needed.** With the whole 2,824.50 as SHARE, tax is 178.14. The test must fail on that.
- A pension with no pay owes nothing at 19,630 taxable.
- For all 565 communes and three regions, the combined rate equals the product worked out in the test from `additional_tax_rates.json`, not a sum. At 7%: 0.4258499, and 0.4187237 in Brussels.
- `has_self_employment_income` on a loss of 1, on 3,000 and −3,000, and on 0 and 0: true, true, false. One euro of profit doesn't cut a pensioner's tax to S's, and nobody's total is the sum of both files. `income_tax_file` is right for a person without a pension, with a pension only, and with a pension and a profit whose larger total is each file's in turn.
- **Run 1 without SHARE, twice:** on the engine; and without it, by following the formulas of P and its imports from the four outputs, as `_formula_reads` in `T/test_nz_axiom_input_closure.py` does. **If the engine refuses, stop the tax part and report. Don't feed zero instead:** that would hide the loop between the runs.

**The engine.** Follow `_engine_rules` in `T/test_be_work_income.py`; run 1 needs its own call, because that one insists on every root input. Add P and its imports, from public rulespec-be at `632e1da1`, to the fixture `be_rulespec_bound_modules.tar.gz` and its provenance. The engine isn't on PyPI, and GitHub's checks don't have it. Build it from `TheAxiomFoundation/axiom-rules-engine` at `engine.commit` in `B/be/axiom_rules_bindings.json`; the docstring of `F/adapters/axiom.py` says how. **A skipped test is not a pass:** `T/test_be_pension_tax.py` must show 0 skipped. If you can't get the engine, write "not run" in the pull request and finish the rest.

**Guards.** Test each twice: by calling it, and through `builder.documents()` with the step on and the fault in a served file or a patched node function. Each must refuse:

- **Switches:** 71 of 72 active; one active and exempt; one without a status; amounts on with receipt off; receipt on with pay or jobs off; a donor profile of version 4; a null constant; `holiday_pay_2025` null, and a number; a P with another sha256.
- **`check_pension_rows`:** a rate row that reads another region's, sex's or band's cell, misses a member, or reads `BUI`; men's and women's rows swapped.
- **`PENSION_READERS`:** a new node on either population that reads or rewrites a US, staging or boundary column; the export or a new node that reads the pension under a rule's input name.
- **`NAMED_VARIABLE_READERS`:** a third node reads run 1's tax; `be.pension_tax.share` reads a run 2 output; the export reads the total.
- **`runs`:** a third node on the binding; one variable in both runs, or in neither; run 2 leaves out SHARE; run 1 leaves out a second input; a binding without `runs` that runs twice.
- **Job step:** two draws with one stream name; `be.pensions.map` on `@3`; another map on `@1`.

**Extend for the step on** the tests that list income bindings, roots, nodes and runs in `test_be_work_income.py`, `test_be_axiom_input_closure.py` and `test_be_work_income_report.py`. Copy `_compose` from `test_be_jobs.py` and add `us_pension_record` as `string`.

## 11. Reports

**Never loosen a limit.** Print `passed` or `failed` beside each mark, and `not measured` where an input is missing. Each script writes one JSON file. Test both on small made-up tables, with a table that passes and one that misses. You have no real records: don't look for any.

### 11.1 Before a build: `tools/check_be_pension_counts.py`

Reads raw US records and applies section 5.1's classes. For each sex and age band, it takes the US share of people with a record times the Belgian population of 7.1, at US weights. It writes the source's version and date.

- Reasons are in `RESNSS1` and `RESNSS2`, dollars in `SS_VAL`: 1 is retirement; 3 and 5 survivor; 4, 6 and 7 dependent; 8, or dollars with no reason, `no_reason`. Code 2 (disability) is skipped. The first that applies wins, in that order. If anyone has a reason and no dollars, no rule covers them: print the number, and every mark as `not measured`.
- These records hold no Belgian job and no region. Treat `job` as false, and say in the file that codes 11 to 14 are therefore too large. The interview status comes from `PEMLR`, coded as in donor profile version 4.
- Print class sizes for 12 cells (two sexes, six age bands), at US weights and at starting weights. Starting weights treat each surveyed household alike, as `be.create` does (`uniform_source_household`). Every mark uses US weights.

| Mark | Limit | If missed |
|---|---|---|
| A. Total from 60, US records only | Within 5% of 2,405,321. Print it against 2,222,763 too, which leaves out 182,558 people with only a civil-service pension | Report |
| B, C. Each sex; each of the 12 cells | Within 5 points; within 10 | Report |
| D. US records from 65, each sex | At least **70%** of the Belgian number | **The step stops** |
| E. Copies of one US person | Same raw values | **Stop** |

### 11.2 After a build: `tools/report_be_pensions.py`

Plain functions on finished tables, as in `tools/report_be_jobs.py`: `person` and `household` as they stand on `be.family_benefits`, and each person's weight before and after calibration. A small `main` reads them from files named on the command line. This script is the one reader, outside the graph, of the US record and class columns. **Every mark uses calibrated weights.** Print each at starting weights too, without a verdict, and test a table that passes at one set and misses at the other. First comes the US-records-only count against the Belgian one, with this line: "After the fill the count matches because it was made to. That is no evidence for the rule."

| Mark | Limit | If missed |
|---|---|---|
| H. Barred people with a pension | None | Stop |
| I. Each region | Within 5% | Fix by fitting, later |
| J. Rate inside each sex and age band | Within 8%. Report the age mix apart | Report. Don't fit |
| K. Pensioners 60 to 64 with a Belgian job | At most 10%. Print the share employed at the interview beside it | Review the rule |
| Widowed share of women pensioners from 65 | Within 5 points of 37.6% (PensionStat) | Women's rates need marital status too |
| Weights | Largest to median at most 5; effective sample at least 3,000 | Report |

**Print without a mark:** the pension rate of married women from 65; the 40,049 Belgian pensioners under 60 this leaves out; the share of pensioners 60 to 64 who are 60 or 61; widowed men (PensionStat: 11.4%); pensioners who work; people from 65 without a pension who work; record holders whose US payments cover under 12 months (`not measured` if no column shows it); couples with one pension; people with a pension and a profit or loss, and the income left out; people and contributions in each of 8.3's three groups.

**Amounts, beside PensionStat,** EUR a month: women 1,957.69, men 2,374.95; BE1 1,970.78, BE2 2,180.34, BE3 2,156.41; total 5,196 million a month. Averages by sex test only the mapping. Never print pensions by past occupation or education: civil servants rank too low. Say so.

### 11.3 Tax marks

| Mark | Limit | If missed |
|---|---|---|
| 1. Total income tax | Held out. No pass mark | Above 0.95 of the published total: look for a wrong reason first. Known pieces are missing |
| 2. Share withheld (contributions plus tax, over gross) for people whose only income is a pension | 13% to 20%. PensionStat: 15.8% (2,076.68 gross and 1,748.95 net a month) | Stop and find out why before anyone reads a tax figure |
| 3. Mark 2 again on the run `pension_credits_off` | Must **fail** mark 2 | Mark 2 can't tell right from wrong. Replace it |
| 4. Tax this change adds, from both files' totals in one build | EUR 8.0bn to 11bn | Review the pension amounts, then the rates |
| 5. Regional shares of tax | BE2 64.1%, BE3 27.1%, BE1 8.7% (Statbel, income 2024), within 3 points | Report |
| 6. People with pay | Within 5% of the employees in the job step's rows. Label it a gate | Don't read mark 1 |
| 7. Regional over State tax | The region's rate in `additional_tax_rates.json`. For pensioners, regional is `(1 + local / state) / (1 + communal) - 1` | As mark 2 |
| 8. Contributions over pensions | None yet: print the share and `no limit yet`. The limit comes with the real bands | As mark 2, once it has a limit |

**Compare the total with EUR 67,345.3 million for 2025** (National Bank): withholding on pay, pensions and benefits (63,890.7), advance payments (1,602.4) and net assessments (1,852.2). Print Eurostat's D51A_C1 (75,672.7, provisional) beside it: it also holds tax on interest and dividends and the special social contribution.

**Known errors to print with any tax figure:**

- Working widows are taxed too much: at 63, with a pension of 15,000 and pay of 28,000, by EUR 1,168 a year (without the work bonus).
- The rules hold no 0.5% funeral levy on civil servants' retirement pensions, so marks 2 and 8 come out slightly low. Don't add it by hand.
- The rules use February 2025's contribution thresholds for January too. They were 2% lower then.

## 12. What turns it on later

| Waits for | Then |
|---|---|
| **Donor profile version 5** | It writes `us_pension_record` and `us_pension_rank`. Marks D and E must pass on real records |
| **The pinned Chronicle feed** | It brings the Statbel counts and the real bands. That change checks the labels, wires GEN's functions in, sets 6.1's removed shares and tail exponent so that averages by sex land within 0.5% of PensionStat's, sets mark 8's limit, and activates the rows. Rates must be within 0.3 points of 7.1's |
| **The four published tax totals of 11.3 in Chronicle** | The report may be used on a build |
| **Holiday pay for 2025** (amounts and tax) | A sourced amount, and a P that takes it apart from the yearly pension: taxed, without contributions |
| **`rank_only` support in shared code** (only for fitting regional counts, after the first run) | `_support_roster` in `compose.py` and `_support` in `gate_bindings.py` refuse that lineage class. Leave both alone: the first run reaches neither |

Tax also waits for section 10's cases on the engine. The change that switches on moves the parked file into `B/be/` and updates the packaged texts and tests.

## 13. Limits, and the pull request

- Don't choose a limit, class order, rate, constant or source. If the code can't do what is written, stop that part, say why, and go on with the rest.
- Don't switch a row on, repin the feed, estimate a missing fact, or use US dollars or US government pensions.
- Don't add a concept, a fitted row, or an exported column.
- Don't change a rule file. Report a new rule fault in the pull request.

**Put in the pull request:** `BASE`; the output of section 9; the engine test's command, last lines and result, run 1 included; the label constants nobody has checked; the fault that each guard caught; and what you didn't run. Mark it ready only when all checks pass. Put no count from US records and no build result in code, tests, text or the pull request.
