# Turning on Belgian pay, contributions and income tax in a test build

This replaces `code/gap/activation.md`. It fixes the findings in `code/gap-check/review.md` and adds breaks that neither file had. It was read at PolicyEngine/microcosm origin/main 57dd330f94c21721227756ac6090638a057abd46 with pull request 2315's change applied by hand. **No test, build or model was run.** The test tables are traced from code, so step 16 may still find a break.

**Max said yes to d4552 on 23 December 2026.** Read DECISIONS.md first: it settles every open choice below.

**Line numbers.** Tests and `tools/build_be_transport_graph.py` are numbered as they stand after 2315. The generator and the package files don't move with it. If anything else has merged since, find each place by the quoted name.

**Short paths.** `be/`, `nz/` and `transport/` sit under `packages/microcosm-build/src/microcosm/build/`. `tests/` is `packages/microcosm-build/tests/engine_free/shared/`. `fixtures/` is `packages/microcosm-build/tests/fixtures/`. `GEN` is `tools/generate_be_target_references.py`. `BUILDER` is `tools/build_be_transport_graph.py`. `FRAME_MAP` is `packages/microcosm-frame/src/microcosm/frame/adapters/axiom_concept_mappings/be.json`.

## 1. What the switch is

There is no flag. The builder turns pay on when all five RSZ pay rows are active and none is exempt (`BUILDER:1285-1318`). It refuses any mix. The same switch brings in contributions, tax and the comparisons.

| | Off | On |
|---|---|---|
| Graph nodes | 45 | 56 |
| Rules bindings | 11 | 14 |
| Input closure entries, and how many are defaults | 170, 145 | 253, 212 |
| Columns barred from export | 15 | 23 |
| Active rows: targets, pre-calibration, holdouts, diagnostics | 18, 565, 0, 0 | 18, 570, 3, 3 |
| Exempt rows | 82 | 71 |

The 11 new nodes all run after calibration: two for pay, seven for contributions and tax, two for comparisons. So **the weights don't change and the export stays refused**. Neither failed release check closes (section 9).

## 2. Decisions to have in hand

1. **Max: yes on d4552.** Record Max's exact words and the date. The design asks for diagnostic builds only. The yes covers the pay map and its annual factor (choices 18 and 21 to 24).
2. **Belgium session: the six compared rows (D3).** Holdouts: tax, ONSS contributions, mixed income. Diagnostics: FPB gross wages, RSZ people with pay, RSZ pay. An independent review must approve the exact rows and name each one (`tests/test_be_decided_rows.py:402-450`).
3. **Belgium session: ONSS, one of two routes.** Route A merges the ONSS 2025 patch and activates six rows. Route B leaves ONSS parked and activates five. The row reads a 2024 fact for 2025, and the closed list wants one period for both, so it can't be active without the patch.
4. **Belgium session: the work-bonus row, on route A only.** Parked or active. The patch adds it parked.
5. **Belgium session: where the approvals for the five other pay sets live.** They reuse the same five row names, and the guard reports a name listed twice. They can't sit in the packaged list beside the main set. The main build doesn't need them; the sensitivity runs do.
6. **Already settled:** D1's 260 days and D2's pension scenario. D1's 224.1 comes with d4552.
7. **Not needed:** d4553. Pensions, GRAPA and unemployment stay parked.

**If Max gives a different scope**, use that. Don't write "diagnostic builds only" as Max's words.

## 3. Merge first

| Order | What | Check that it's there |
|---|---|---|
| 1 | **Pull request 2315.** It lets the two comparison nodes hold active rows and bars capital gains. It replaces the old "separation patch" step | `git grep -n permitted_comparisons origin/main -- test_support` prints the helper |
| 2, route A only | **The ONSS 2025 patch and a feed repin.** Follow `code/onss-2025/rebuild.md`, steps 1 to 8, in its own pull request. The `--pin-feed` command alone isn't enough: `tests/test_be_work_income_report.py:126-140` compares a fixture with the pinned feed, `be/additional_tax_rates.json` records the feed's hash, and `tests/test_be_create_inputs.py:573` holds artifact line numbers | `git grep -n 'REBUILD:'` prints nothing |

If the ONEM 2025 package is ready, one repin can carry both.

**Undo:** each is its own pull request, so revert it on its own.

## 4. Steps

Work on one new branch from the merged main. Run everything from the repository root, in its environment. Commit after steps 5, 7, 11 and 15, so that each undo is small. "Undo" means before the commit; after it, revert that commit.

### Step 1. Branch and draft pull request

- **Do:** `git fetch origin && git switch -c be-pay-on origin/main`, then open a draft at the first pushed commit. You need its number: the six compared rows cite it as `session_reviewed_pr<N>`.
- **Expect:** a clean tree. `BE_CHRONICLE_ARTIFACT` points at the artifact that `be/chronicle_feed.json` pins, and `python tools/generate_be_target_references.py --check` prints nothing and exits 0.
- **Undo:** delete the branch.

### Step 2. Teach the generator about active rows

- **File:** `GEN`.
- **Edit:** the constants and `_reference` (`:930-992`). Today `_reference` copies a reason into both `parking_reason` and `notes`. Add a `note` argument that writes `notes` only, and refuse an active row that has a reason.

| Lines | New content |
|---|---|
| `:74` | `PAY_DECISION = "adopted_d4552"` |
| after `:76` | A new constant, `SESSION_REVIEWED = "session_reviewed_pr<N>"` |
| `:72-73` | Comment: Max decided pay (d4552); Max decided legal pensions too (d4553), and that step is not built yet; the Belgium session reviewed the compared rows in this pull request and has the rest |
| `:10`, `:17-19` | Docstring: `be.earnings.map` reads the pay bands; Max decided pay |

- **Expect:** nothing to run yet.
- **Undo:** `git restore tools/generate_be_target_references.py`.

### Step 3. Activate the eleven rows in the generator

- **File:** `GEN`. The packaged JSON is generated, so don't edit it by hand.

| Lines | Edit |
|---|---|
| `:424` | `WAGE_STATUS = "active"` |
| `:425-429`, `:1526` | Turn `WAGE_REASON` into a note: BE-MC3's pay map reads these classes; Max decided d4552, with the scope in DECISIONS.md; the builder adds the map only when all five are active and none is exempt. Pass it as `note`. Keep a note: a test helper deletes it and fails if there is none |
| `:1507` | Docstring: five active rows |
| `:2204`, `:2220`, `:2236` | The three holdouts become `active`, with `SESSION_REVIEWED`. On route B, leave `:2220` as it is |
| `:2208`, `:2224` | Notes: the rule runs after calibration, on its named binding. On route B the ONSS text stays a parking reason with the new pay wording |
| `:2239-2245` | Note for mixed income: `be.encode.work` adds the two parts and `be.evidence.work_income_holdouts` compares the total. Keep the growth and gap sentences; two tests read them |
| `:2338` | This prefix gives every holdout a parking reason. Keep it for parked rows, and start active rows' notes with the same sentence |
| `:2440`, `:2488`, `:2557` | The three diagnostics become `active`, with `SESSION_REVIEWED` |
| `:2443-2453`, `:2491-2500`, `:2560-2569` | Notes: drop "has no producer" and "waits for Max's answer". Keep "equal table 17's" and "Severance and simple departure holiday pay are left out" |

- **Undo:** as step 2.

### Step 4. Correct every other generator text

| Lines | New content |
|---|---|
| `:179-183` | `EURO_INPUTS_REASON`: `be.earnings.map` writes pay, after calibration. This text feeds two rows that stay parked, `fpb_unemployment_benefit_expenditure` and `fpb_grapa_expenditure` |
| `:193-196` | `HOLDOUT_RULES_REASON`: remove it if nothing uses it. Route B, or a parked bonus row, still does |
| `:547-560` | Pay's `awaits` names `be.earnings.map` and the RSZ rows it reads. **Don't empty the list:** `packages/microcosm-build/src/microcosm/build/money_normalization.py:271-281` refuses that. The reason starts `adopted_d4552, choice 18: ` and says that pay is still never converted at the rate |
| `:591-602` | Money description and status: Max decided pay |
| `:1594-1599`, `:1687`, `:1713-1718` | Pay bands: `be.earnings.map` reads them. Pay runs: none is packaged |
| `:1909-1919`, `:1922-1928` | Surfaces: pay is decided and its rows are active; pensions stay open with d4553 |
| `:2116` | "One diagnostic", not "one parked diagnostic" |
| `:2159-2165`, `:2529-2542` | Docstrings: which rows are active, and who decided |
| `:3455`, `:3456`, `:3457` | Package descriptions of the pre-calibration rows, holdouts and diagnostics. `:3457` also says no node reads the file; `be.evidence.work_income_diagnostics` now does |
| `:3601`, `:3678` | Inventory texts that call the classes parked or pay open |

- **Avoid** the words "quantile map writes": `tests/test_be_money_normalization.py:339-340` bars them, and `awaits` doesn't need them.
- **No edit needed at `:3438-3453`.** The review lists it, but that text covers the calibration rows, and all of those except demography stay parked.
- **Expect:** `git grep -n -e d4552 -- tools/generate_be_target_references.py` shows no line that calls pay open, pending or waiting.
- **Undo:** as step 2.

### Step 5. Regenerate the reference files

- **Command:** `python tools/generate_be_target_references.py`, then the same with `--check`.
- **Expect:** both print nothing and exit 0. A stale file gives "Stale generated resource(s)" and its path.
- **Changes in** `be/`: `precal_references.json` (5 rows), `holdout_references.json`, `diagnostic_references.json`, `target_references.json` (two parking reasons), `reference_inventory.json`, `earnings_bands.json`, `quantile_surfaces.json`, `money_normalization.json`, `money_normalization_hold_fixed.json`; and in `tools/be_pay_scenarios.json`.
- **Check the diff:** only statuses, labels and texts move. No selector, fact key, number or `selector_sha256` may change. If one does, stop: the artifact isn't the pinned one.
- **Undo:** `git restore packages/microcosm-build/src/microcosm/build/be tools/be_pay_scenarios.json`.

### Step 6. Edit the hand-kept package files

| File and lines | Edit |
|---|---|
| `be/reference_selection.json:211`, `:216`, `:221`, `:226`, `:231` | Remove the five pay exemptions |
| `:370`, `:375`, `:380`, `:414`, `:419`, `:424` | Remove the six compared exemptions. On route B keep ONSS (`:375`) and copy its new parking reason into `reason` |
| `:199`, `:204` | **These two stay.** Copy the new `parking_reason` of the unemployment spending row and the GRAPA row from the regenerated `be/target_references.json`. A test wants the texts equal |
| `be/spec/bundle.yaml:18-21` | Pay is decided and pensions are open |
| `be/spec/catalogs.yaml:176-179` | `be.earnings.map` writes pay after calibration, in euros of 2025; before that the column holds raw US dollars |

- **Keep** the `diagnostic_references` entry with an empty `exempt` list. The code allows it, and a test looks the entry up.
- **Expect:** exemptions 40, 26, 5 and 0 (targets, pre-calibration, holdouts, diagnostics). See the count table in section 5 for the other routes.
- **Undo:** `git restore` on the three files.

### Step 7. Correct the builder's texts

- **File:** `BUILDER`. Edit the comment on `MONEY_READERS` (`:818-820`), the docstring of `pay_step_released` and the docstring of `pay_nodes` ("or nothing while d4552 is open"). The switch still exists; only its state changed.
- **Reword the "Pay waits for Max's answer" line** in `documents()`; don't remove it. It is the text for the off state, which the tests still build in memory. Start it with "Pay is off".
- **Expect:** no change in behaviour while pay is on.
- **Undo:** `git restore tools/build_be_transport_graph.py`.

### Step 8. Write the graph and rules files, once

- **Command:** `python -m tools.build_be_transport_graph`, with `tools/be_work_income.json` still there.
- **Expect:** "Belgium transport graph resources match the generator." It writes five files in `be/`: `transport_graph.json`, `concept_mapping.json`, `axiom_rules_bindings.json`, `axiom_input_closure.json` and `checks.json`.
- **Expected noise:** the writer turns `\uXXXX` escapes into characters. That touches 28 lines of the closure, 1 of the bindings and 2 of the checks file, with no change in meaning.
- **Don't run it twice.** A second run stops with "be_work_income.json repeats packaged entries". Nothing is written in that case.
- **Undo:** `git restore` on the five files.

### Step 9. Copy two rows into the frame's mapping

- **File:** `FRAME_MAP`, by hand. The builder reads it and never writes it.
- **Edit:** add the two `mapping_bindings` from `tools/be_work_income.json` at the **end** of the `bindings` list, in the same order. Both feed `belgium_worker_work_bonus_supplied_reference_annual_remuneration` from pay, scaled by 1.1601963409192324 (260 / 224.1). One names the `employee_contributions.yaml` module, the other `self_employed_oracle_pipeline.yaml`. The list goes from 109 to 111. Keep the file's one-space indentation; don't reformat it.
- **Not before step 8:** step 8 would refuse the repeats.
- **Undo:** `git restore` on the file.

### Step 10. Delete the income file

- **Command:** `git rm tools/be_work_income.json`. Its content is in the package now.
- **Also edit** `BUILDER`: `merge_work_income` (`:1836-1877`), the `WORK_INCOME` constant and the `if WORK_INCOME.is_file()` branch have nothing left to do. Remove them, with the two test cases that cover only them (section 6).
- **Undo:** `git restore --staged --worktree tools/be_work_income.json tools/build_be_transport_graph.py`.

### Step 11. Check the result

- **Command:** `python -m tools.build_be_transport_graph --check`, then a count of the package files.
- **Expect:** the same line as step 8, and the "On" column of section 1. "Generated resource is stale: …concept_mapping.json" means the rows in step 9 are missing or in another order.
- **It covers less than before:** without the income file, `--check` compares only the graph and the concept mapping. Tests guard the other three files.

### Step 12. Refresh the coverage report

- **Command:** `uv run --no-sync python tools/refresh_concept_coverage.py --engine axiom-be`.
- **Changes in:** `docs/concept-coverage/axiom-be.md` and `packages/microcosm-frame/tests/golden/concept-coverage/axiom-be.json`.
- **Undo:** `git restore` on both.

### Step 13. Regenerate the golden spec

- **Command:** the script in `code/onss-2025/rebuild.md`, step 7. It rewrites `packages/microcosm-build/tests/golden/be_country_spec.json`.
- **Expect:** the fingerprint and the hashes of the files changed above move, and so do any texts it copies from `spec/`. Nothing else.
- **Do this last among the package edits,** and again after any later one.
- **Undo:** `git restore` on the file.

### Step 14. Fill in the closed list

- **File:** `fixtures/be_decided_rows.json`, by hand. The generator must never write it. Add one group per `contract_target_id`: one for pay and one for each compared row, seven in all (six on route B, eight with an active bonus row).

**The pay group**

| Field | Value |
|---|---|
| `resource`, `status`, `card_row`, `period` | `precal_references`, `adopted_d4552`, `BE-MC3`, `"2025-Q1"` |
| `purpose` | `contract_target_id` rsz_employed_workers_by_daily_wage_class; `reference_set` precal; `target_role` pre_calibration; `precal_use` quantile_surface:wages; `entity` person; `measure` people; `family` wage_distribution; `assertion_policy` observed_only; `value_operation` sum; `expected_member_count` 24; `period_match_policy` exact |
| `decision` | `id` d4552; `decided_by` Max; `decided_on` and `words` as in DECISIONS.md; **`scope` "BE-MC3"**; `note` the limit to test builds, as in DECISIONS.md |
| `review` | null |
| `rows` | Five. Each has `name`, `selector_sha256` and `metadata` with four keys: `quantile_surface_resource`, `daily_wage_class`, `daily_wage_lower_eur`, `daily_wage_upper_eur` |

**`scope` must equal `card_row`** (`tests/test_be_decided_rows.py:676-677`), so "diagnostic builds only" goes in `note`. Don't drop it.

**The compared groups.** Status `session_reviewed_pr<N>`. `decision.id` is `microcosm#<N>`, `decided_by` is "Belgium session", `scope` is the card row. `review` holds the review file, its sha256, verdict APPROVE, and `covers` with exactly that group's rows, written `<resource>.<name>`.

| Row | Resource | Card row | Period | Row `metadata` |
|---|---|---|---|---|
| `eurostat_d51a_c1_individual_income_tax` | holdout_references | BE-MC5 | 2025 | `source_period` "2025", `holdout_use` "validation_comparator" |
| `onss_worker_personal_contributions` | holdout_references | BE-MC6 | 2025 | The same after the ONSS patch. Take it from the regenerated row; its ageing fields should be gone |
| `fpb_net_mixed_income` | holdout_references | BE-MC3 | 2025 | As the tax row |
| `fpb_gross_wages_and_salaries` | diagnostic_references | BE-MC5 | 2025 | `source_period` "2025", `reuses_inputs` as in the row |
| `rsz_people_with_pay` | diagnostic_references | BE-MC5 | "2025-Q1" | `source_period` "2025-Q1", `reuses_inputs` empty |
| `rsz_pay` | diagnostic_references | BE-MC5 | 2025 | `source_period` "2025", `reuses_inputs` as in the row |

- Take every `selector_sha256` from `resolved_reads` in the regenerated `be/reference_inventory.json`, and every other `purpose` field from the row itself. `work/entries.py` beside this file prints all of them from origin/main.
- **The order matters.** The reviewer approves the exact rows first. Then the review's sha256 goes into the list.
- **Undo:** `git restore` on the file.

### Step 15. Update the decision records and report texts

| File | Edit |
|---|---|
| `fixtures/be_money_decisions.json:213-234` | Replace `open_with` with the decision: card d4552, Max, date. `scope`: no longer "applies only on a yes". `gap`: pay is no longer raw dollars |
| `fixtures/be_work_income_decisions.json:17-18` | The same for D1's annual factor. The 260 days stay the session's |
| `tools/report_be_money.py` `PAY_LABEL` | "Raw US dollars. Nothing converts, maps or exports it." is now false. Say euros of 2025 from the RSZ map, and not exported |
| `tools/report_be_work_income.py:3-6` | Docstring: the steps are on |
| `changelog.d/` | A new fragment, for example `be-pay-on.changed.md`. State the scope and that no weight, target or export changes |

- **Then search:** `git grep -n -e d4552 -e 'raw US dollars' -- packages/microcosm-build tools`. Every line left must be a decision record, history or a test's off case. `tests/test_be_pay_map.py:1-6`, `tests/test_be_target_references.py:3759-3775` and its comment on choice 24, and `tests/test_be_money_normalization.py:5` and `:211` hold comments to update.
- **Undo:** `git restore` on the files.

### Step 16. Change the tests and run them

- **Do:** section 6. Then run the Belgian files, `tests/test_country_spec.py`, `tests/test_transport_holdout_separation.py` and the frame package's mapping tests, and both `--check` commands.
- **Expect:** all pass. A failure that section 6 doesn't list is new information. Trace it before changing the test.

### Step 17. Review and merge

- **Independent review** of the whole change, and of the list entries against Max's words. No check in the code can tell whether a decision was made.
- Repeat step 16 on the commit that will merge.
- **Undo after the merge:** `git revert` the merge commit in its own pull request. That restores `tools/be_work_income.json` too. Then run both `--check` commands. Label any build made in between as made with pay on.

## 5. Counts by route

The old list said to add one to its counts for the bonus row. That was wrong.

| Count | Six rows, no bonus row | Route A, bonus parked | Route A, bonus active | Route B, ONSS parked |
|---|---|---|---|---|
| Exemptions, total | 71 | 72 | 71 | 72 |
| Exempt holdouts | 5 | 6 | 5 | 6 |
| Rows labelled `pending_session_decision` | 44 | 45 | 44 | 45 |
| Active holdouts | 3 | 3 | 4 | 2 |
| Decided rows in the list | 595 | 595 | 596 | 594 |
| Digests checked | 594 | 594 | 595 | 593 |

Section 6 uses the first column. It applies only if the ONSS patch lands without its bonus row, so **read your own column before you type a count**.

## 6. Tests that break, and what each should say

Each of these guards something. Restate it; don't delete it. "Off case" is the helper below.

### First, add an off-case helper

Several tests need the package with pay off. After step 10 nothing on disk shows it. Add a helper to `test_support/microcosm_build/`, beside 2315's `be_comparisons.py`. Working on copies, it must:

- park the five pay rows as `requires_wage_map` and the compared rows under any inactive status, and add an exemption with the same status for each;
- remove the three income bindings, period label `2025`, the three module paths and their 83 closure entries;
- remove the two mapping rows from the package's mapping and from the one the builder reads from `FRAME_MAP`, so point `BUILDER`'s `MAPPING` at a temporary copy;
- reset the barred export columns to the 15 family-benefit outputs.

Parking only the pay rows isn't enough. The builder would then refuse the active compared rows, and after that the three income bindings, which nothing runs.

Give the helper its own test: with it, `documents()` returns 45 nodes and no pay reader.

### tests/test_be_target_references.py

| Test and line | Why it breaks | What it should say |
|---|---|---|
| `_undecided_label` :751 | Pay is decided | Drop the pay branch. The docstring no longer says the diagnostics wait for d4552 |
| `test_documents_are_value_free…` :908 | Expects pending labels | Pay rows carry `adopted_d4552`; the compared rows carry `session_reviewed_pr<N>`. Also assert that no active row has a `parking_reason` |
| `test_undecided_rows_say_who_decides_them` :950 | Counts and the d4552 sentence | `pending_d4553` 27 and `pending_session_decision` 44, with no pay label. The loop checks that the three diagnostics are active and cite the review |
| `test_counts_by_family…` :983, at :1024 | 18, 565, 0, 0 | 18, 570, 3, 3 |
| `test_combined_diagnostics_read…` :1205, at :1289 and :1321 | An active row has no `parking_reason`: KeyError | Read both sentences from `notes` |
| `test_held_out_income_waits_for_no_factor…` :1592 | The same KeyError | Read `notes` only |
| `_surface_violations` :2200, at :2250 | Expects `pending_d4552` | `adopted_d4552`. Line 2232 follows the generator's constant. The docstring says wage rows are active |
| `test_surface_mutants_are_caught` :2372, case `wage_row_activated` | The row is active already, so nothing is caught | Rename it `wage_row_parked`; the mutant parks one row, and `wage_row` is still the finding |
| `test_the_money_status…` :3363 | "Pay is open with Max" | The status says that Max decided pay, and names d4552 |
| `test_only_demography_and_commune_support_are_active` :3658 | Four fixed sets | Pre-calibration gains `rsz_employed_workers_by_daily_wage_class`; holdouts and diagnostics hold the three contracts each. **Calibration stays demography only.** Rename the test |
| `test_reference_selection_exempts_all_parked_rows` :3716 | 40, 31, 8, 3 | 40, 26, 5, 0 |
| `test_reference_exemptions_match_their_rows` :3736 | Fails if step 6 skips `:199` and `:204` | No change |
| `test_rsz_wage_rows_pin_the_parking_reason` :3750 | KeyError | Active, no `parking_reason`, and a note that equals the generator's and names BE-MC3 |
| `test_quantile_surfaces_stay_outside_the_graph` :3759 | Probably passes: the pay node selects the annual bands, not this file | Run it first. Only its comment is stale |

The tests from :3911 need the artifact and pass after step 5.

### tests/test_be_decided_rows.py

| Test and line | Why it breaks | What it should say |
|---|---|---|
| Module docstring | It says no listed row has an unknown field | The pay and compared rows have some, and the list holds them |
| `_group` :477, used at :639 | It expects one group per resource | Take the card row or the contract too |
| `test_packaged_rows_are_the_decided_rows` :591 | 584 | 595 |
| `_PERMITTED` :616 | Three groups | Add the seven, with 5 rows for pay and 1 for each other |
| `test_packaged_records_hold_up` :667 | Three scopes, three year records | Add the seven scopes, each equal to its card row. The year list gets seven more `None` |
| `test_listed_digests_match…` :685 | 583 | 594 |
| `test_open_decision_is_refused` :712, case `d4552` | The row is on the list | Drop that case and keep `d4553`. Add one: a pay row relabelled `adopted_d4553` is refused, because it no longer equals its entry |
| `test_decision_for_another_row_is_refused` :717 | It switches on a pay row | Use the pension row with `adopted_d1902` |
| `test_undecided_row_switched_on_is_refused` :743 | Four cases are decided now | Remove ONSS and the three diagnostics. Keep the three targets and the NBB row. On route B keep ONSS |
| `test_exemption_under_a_doubled_suffix…` :877 | The pay exemption is gone | Use the pension row |
| `_switch_on` :494 and `_pay_on` :1549 | They need parked rows, and `_pay_on` deletes a note | `_pay_on` starts from the packaged rows and only applies the run's classes |
| `test_a_runs_pay_rows_carry…` :1590 | As above | The same statement, from the packaged rows |
| `test_each_pay_set_needs_its_own_list_entry` :1604 | The packaged list holds the main set | For the five other sets: they fail against the packaged list and pass when the main group is replaced by their own |
| `test_the_main_entry_doesnt_cover_a_pay_run` :1615 | It adds an invented main entry | Use the packaged one |

### tests/test_be_transport_graph.py

| Test and line | Why it breaks | What it should say |
|---|---|---|
| `test_builder_refuses_money_inputs` :136 | Five named readers may read pay | Leave out each named reader's own columns, as the list already does for the normalizer and rent |
| `test_packaged_bindings_are_all_family_benefits` :477 | It expects no other binding | Eleven family bindings, and exactly `worker_contributions`, `self_employed_contributions`, `individual_income_tax`. Rename it |
| `test_other_binding_leaves_family_nodes_unchanged` :484 | Three others are packaged | Compare the family subset; the others are the three plus the toy; leave the income nodes out of the node list |
| `test_other_binding_requires_declared_period` :625 | The error names `worker_contributions` first, not the toy. **Missed by the old list and the review** | Give the toy its own year label, delete that one, and still match the toy's name |
| `test_other_binding_period_matches_its_label` :1968, three cases | The same. **Missed by both** | The same |
| `test_documents_follow_the_policy_year` :973 | Pay for 2026 is refused earlier: "Income bindings must run for 2026" | Run it on the off case, for both the 2026 and the 2025 graph. Add an assertion that the packaged switch refuses 2026 with that message |
| `test_money_aged_to_another_year_is_refused` :1000 | The same refusal comes first | Use the off case for the first block. The second block holds |
| `test_one_rule_date_error_lists_every_binding` :1945 | It moves only the family bindings, but expects all 14 in the error. **Missed by both** | Expect the family bindings only |
| `test_generator_runs_every_binding_check` :2299, case `other` | With pay on, the builder makes a node for the toy too, so the refusal never comes | Run that case on the off case; the message stays "must run exactly once" |
| `test_composes_through_export…` :2422 | The graph now needs `person.employment_income`, and three bindings run for the year with no view | Add the column to `create_outputs`. In the loop: family bindings run "2025-09" and have a view; income bindings run "2025", have none, and follow `be.encode.work` |

### tests/test_be_axiom_input_closure.py

Every table here counts `Child` modules. **Keep them and scope them to `Child`.** Then state the three income modules beside them: 4 roots (2 encoded, 2 defaulted), 20 (4 and 16) and 59 (10 and 49).

| Test and line | Why it breaks | What it should say |
|---|---|---|
| `test_the_bindings_cover_every_child_module…` :210 | 14 bindings | The eleven with a view cover `Child`; the other three are named |
| `test_every_root_is_encoded_or_defaulted` :225 | The totals, the `Child.` label, and a check that only concepts encode | Totals 253, 41 and 212. Income roots carry their own entity, and eight of them are encoded by a graph node |
| `test_child_is_live_only_through_each_view` :258 | `del row["views"]` on a binding without views: KeyError | Family bindings only; still 170 |
| `test_dropping_any_default…` :269 | 145 | 212. The loop holds for the new entries |
| `test_it_closes_child_roots_only…` :334 | `Child` only | Entities `Child`, `Person` and `Household`; 170, 72 and 11 entries |
| `test_every_default_is_cited…` :353 | 145 | 212. The status still names BE-MC13, d2865 and `new_default`. Add: it says that the session set 67 |
| `test_the_mapping_encodes_the_rest…` :372 | Eight entries are encoded by a graph node | The `Child` statement stays at 25. Add the 16 income ones, eight from each source |
| `test_each_binding_has_one_child_view…` :497 | The income bindings have no view | Family bindings only; the income bindings declare none |

I checked the other tests in this file against the 83 new entries. They should hold.

### tests/test_be_family_benefits_run.py

| Place | Why it breaks | What it should say |
|---|---|---|
| `_fact_extracts` :136 | The run now reads the RSZ classes and the compared facts | Add the RSZ class fixture's 2025-Q1 lines and the comparators fixture. Leave out its FPB 2025 gross wages line (`6f2ce9ba…`), which the money fixture already holds: a repeat would make one row match two facts. **The two RSZ diagnostics have no fixture:** extract table 7 and the annual pay facts from the pinned artifact first |
| `_FakeDenseProgram` :233 and `from_file` :262 | They accept `Child` and one month | Also accept `Person` and `Household` for calendar year 2025 |
| :374-375 | 11 modules, 170 roots | 14 and 253 |
| :430 | Pay is raw dollars | Pay is a whole number of cents, zero stays zero, and the amounts aren't the donor's six values. Take the expected values from the pay map's own function |
| :434 | 12 columns | It should stay 12 |

### tests/test_be_pay_map.py

| Test and line | What it should say |
|---|---|
| Docstring, `_switch` :74 | `_switch` parks the rows it isn't asked for, and `exempt=True` adds the exemptions back |
| `test_the_packaged_switch_is_off` :236 | Rename it. `pay_step_released` is True, `check_pay_nodes` accepts the packaged graph, and the bands' status is `adopted_d4552`. Keep every refusal, starting from the off case |
| `test_some_pay_rows_never_release…` :274, `test_an_active_row_that_is_exempt…` :297 | No new wording; `_switch` fixes them |
| `test_the_switch_adds_only…` :302 | Compare the off case with the packaged graph. It adds all eleven nodes now. Take the added inputs from the packaged closure, not from the deleted file |
| `test_a_pay_run_is_refused_while_the_switch_is_off` :366 | Use the off case |

### tests/test_be_work_income.py

After step 10, `documents()` returns only the graph and the mapping. **Nearly every test that uses `merged` then stops with a KeyError**, not just the ones the review lists. Two changes fix most of them:

- `merged` becomes the packaged bindings, closure and checks file, plus what `documents()` returns;
- `_income_file()` rebuilds its parts from the packaged bindings and entries that aren't `Child`.

| Test and line | What it should say |
|---|---|
| `test_switch_off_leaves_the_income_rules_out` :111 | Use the off case |
| `test_switch_on_says_who_set_the_income_defaults` :142 | It compares merged text with packaged text, and they are the same now. Assert the packaged openings directly: 14 modules, 212 defaults, 67 of them the session's |
| `test_the_graph_says_pay_waits_only_while_it_does` :174 | The packaged graph says pay is mapped; the off case says it is off |
| Refusals :299-362 | Mutate the packaged documents. Year, factor, shared value, node, entity and rule dates keep their messages. "Repeats packaged entries" and "changes packaged period" test only `merge_work_income`, so they go with it |
| `test_each_income_assumption_has_its_decision_record` :929 | No file status to read. D1's factor cites Max's decision instead of `open_with` |

### tests/test_be_work_income_report.py

| Test and line | What it should say |
|---|---|
| `switch_on` :54 | It has nothing to switch. Keep it as the packaged state, and correct its docstring |
| `test_an_active_exempt_row_is_refused` :187 | The packaged exemption is gone. Add one to the copy; the refusal stays |
| `test_no_compared_row_is_active_while_the_switch_is_off` :212 | Use the off case |
| `test_a_run_needs_the_switch` :677 | Use the off case |

### tests/test_be_money_normalization.py and tests/test_be_money_decisions.py

| Test and line | What it should say |
|---|---|
| `test_the_self_employment_texts…` :620, at :638 | Read `notes`; an active row has no `parking_reason` |
| `test_every_disclosure_states_who_decided…` :649 | Pay starts `adopted_d4552, choice 18: `. The rule against `adopted_` stays for the rest of the file: take pay's own reason out of the body, then check it |
| Money decisions, label rule :254-259 | A third form: decided by Max gives `adopted_<card>`. The session's own label and `pending_<card>` keep working |
| `test_every_money_choice_has_its_decision_record` :304 | Only d4553 is open. Assert d4552's record: Max, date |
| `_pay_decided` mutant :368 | Replace the new label, so the mutant still changes something |

`tests/test_be_money_normalization.py:202-217` and `:474-484` keep their rule: pay is never converted at the rate.

### Tests that pass once a step has run

| Test | Step |
|---|---|
| The two frame tests of the committed coverage report, in `test_axiom_concept_mapping.py` and `test_concept_mapping.py` | 12 |
| `tests/test_country_spec.py`, golden file for `be` | 13 |
| `tests/test_be_gate_manifest.py`, barred columns | 8 |

`test_be_unit_declarations`, `test_be_create_inputs`, `test_be_geography`, `test_be_release_publication` and `test_be_additional_tax_rates` should hold. So should `test_be_money_report`: it compares the pay label with the tool's own constant. The graph's new rate nodes hold the rates themselves, not the file's name, which is what the last one checks.

## 7. The test build

**Before it:** the merged commit, a clean checkout, and a date inside the wage factor's validity, 22 December 2026 to 30 June 2027.

**Command:** `python tools/build_transport.py --country be --resume auto --out <dir> --source populace_us_donor=<donor .h5> --source be_chronicle_facts=<consumer artifact> --source rulespec_be=<rulespec-be tree at 632e1da1>`, run under `heavy_run.sh` with four threads, as on 23 December.

**Expect exit code 1 with a gate refusal.** That is the normal result.

| Check | Expected (from the session's design, `design-v3.md`, "Release PR") |
|---|---|
| Weights | Identical to a 2025 build with pay off, same facts and donor |
| Mean mapped pay per person with pay | About EUR 43,733 |
| Contributions before the bonus, over pay | 0.1307 |
| Each pay class's share | Inside the bound for tied pay |
| Comparison nodes | Both ran after `be.calibrate`, on six rows, or five on route B |
| Export | Refused by the two failed checks and the missing cell evidence, and by nothing new |

**If the weights differ, stop.** Something that calibration reads has moved.

**The reports are functions, not commands.** The old list said to "run" them. `tools/report_be_money.py` has `frame_report`. `tools/report_be_work_income.py` has `comparison_rows` and `work_income_totals`. `BUILDER.run_documents(name)` returns one sensitivity run's documents. Someone must write the short script that calls them on the finished build. The ten sensitivity runs also need decision 5 in section 2.

**When the results are read:** FPB's 2025 net mixed income is EUR 39.83bn, while NBB's later gross figure is EUR 38.76bn. Net should be below gross, so the FPB figure looks out of date. Say so beside any gap on that row.

**Undo:** keep the output folder, labelled as made with pay on. The build publishes nothing.

## 8. If Max says no

Nothing above applies. The five rows stay parked and the package shows no pay. The design's section 9 has a separate route, which converts US pay to euros. It needs its own list. 

## 9. The two release checks

**Switching pay on closes neither.** Both read only the rows that calibration fits. Every node the switch adds runs later, and the compared rows are never fitted.

| Check | Passes when | Today |
|---|---|---|
| `target_profile_coverage` (`be/checks.json:48-63`; `transport/gate_bindings.py:800-834`) | At least one fitted row in each of demography, fiscal_income, income_tax, social_security and caseloads. It tests no value | Demography only |
| `national_and_nuts1_admin_aggregates` (`be/checks.json:26-39`; `transport/gate_bindings.py:645-734`) | At least one fitted row for the country and one for a region, and every one of those rows within 5%. A row's own tolerance doesn't count | 18 regional rows pass; no country row |

**The shortest honest route is four new rows, all for the whole country.** Fit them in this order. The first closes the country level, so the second check could pass long before the first one does.

### What each missing family needs

| Family | Published fact | What the model would measure | Decision needed |
|---|---|---|---|
| **caseloads** | ONEM: **326,794** payments a month on average in 2025, full unemployment with the exempt and training groups. Same series as the 323,029 for 2024 | `receives_unemployment_benefit`, a yes or no per person, from a receipt rule that runs before calibration. Nothing makes it, and the population has no unemployment column | Session: choice 5 allows the policy year's own count. It must still choose the rule, and accept a monthly average of payments as a stand-in for people |
| **social_security** | NBB: **EUR 5,105.5m** of compulsory contributions by the self-employed, 2025, provisional | `belgium_self_employed_selected_annual_social_contribution`, which the merged rule computes today, after calibration | Session: a new target row. It must settle the clash described below |
| **fiscal_income** | Statbel: **2,222,427** joint and **4,634,514** individual declarations with income above zero, income year 2024 | A count of tax units by type, with `joint_declaration_indicator` or its individual twin. The two rows are parked and read income year 2023 | Session: BE-MC4's stand-in for who files jointly, and choice 1. Max: d4553, because a pension is often a person's only income |
| **income_tax** | Statbel: **EUR 65,321,680,551** of total tax, income year 2024: EUR 60.90bn state and regional, EUR 4.42bn communal | Tax per declaration, from the couple rules. The merged tax step can't be used: it taxes each person alone, and it makes the measure of the held-out Eurostat row | Max: d4552 and d4553. Session: which of Statbel's and Eurostat's totals is fitted and which stays a check. They measure nearly the same tax |

### What to know about each

**Caseloads.**
- **Shortest of the four.** It needs no pay, no euros and no answer from Max. The receipt rule is the real work.
- The figure is an average month of payments, 288,077 jobseekers, 7,248 exempt from seeking work and 31,469 on study or training exemptions. The model's flag must mean the same: paid in an average month, not at any time in the year. ONEM's 422,050 distinct people in 2025 answers the second question, for a narrower group.
- A Chronicle package for it is written in `wave3/onem-2025`. It isn't uploaded, tested or merged. The parked row (`be/target_references.json:3849`) then needs the 2025 fact.

**Social security.**
- **It has no target row at all,** so this one starts from nothing. ONSS worker contributions must stay held out, and the donor can't tell civil servants apart, so a flat rate would overcharge them (design, "Why contributions can't be a target").
- **The clash:** the rule reads `belgium_self_employed_gross_professional_income`. That is the measure of the held-out FPB mixed-income row, and shared code refuses a pre-calibration output with a held-out measure (`transport/compose.py:3330-3338`). Fitting it would also move the income that row is meant to check. The session must decide whether mixed income then becomes a diagnostic.
- It needs self-employment income in euros before calibration. The rule reads whether a person has pay, not how much. Whether that may happen before d4552 is answered is for the session to settle.
- **A shorter candidate, but a weaker one:** INASTI's **1,327,994** affiliated self-employed people and helpers on 31 December 2025. It needs no euros and no rule, only a flag for self-employment income. But it counts affiliations on one day, helpers and people with no profit included, and it says nothing about contributions. **I don't recommend it as the only row in this family** unless the session and its reviewer agree that a head count is what the check asks for.

**Fiscal income.**
- **B.4 is shorter than A.1.** The A.1 bands need income amounts, a measurement proof and an ageing profile, which is declared but deferred (gap G21). B.4 needs none of those.
- B.4 needs tax units (gap G15) and a yes or no on positive income, which depends on pay, profit, pensions and benefits.
- The parked rows roll income year 2023 to 2025 by population. Income year 2024 is published, but the session must approve the move.

**Income tax.**
- **The longest, and it finishes last.** It needs pay in euros, pensions, couples' joint tax and a step from income year 2024 to 2025. A national total is a new row, not one of the 19 parked B.1 rows, which are deciles and percentiles.
- B.1's open question on the tax definition now has an answer: IBSA's method note says that Statbel's total is state tax, regional included, plus communal tax.
- The fitted measure needs its own module and column, separate from the held-out row's.

### What every one of the four must also do

1. Make its measure before calibration. Belgium has no file for that today; New Zealand has the working code (gap G06).
2. Fit within 5%, without pushing the weights past their limits: largest to median at most 5, effective sample at least 3,000, total weight changed by at most 2.5%.
3. Show enough donor support (`be/checks.json:170-246`).
4. Have a recorded decision, a closed-list entry and an independent review.

**Passing both still doesn't open the export.** `reported_cell_support` refuses it too, and a release needs the rest of gap.md.

**Not a route:** a national population row. The code would accept it for the country level, but it only repeats the sum of the 18 regional rows.

### Sources

All were retrieved on 23 December 2026 by the agents in `targets/` and `wave3/`, who read them on the publisher's own page or file. I didn't fetch them again. A second agent checked every one except the ONEM total of 326,794, which rests on one agent's reading. NBB's file doesn't state its unit; EUR million is inferred from an FPB table that matches.

| Figure | Publisher and document | Address | Licence |
|---|---|---|---|
| 326,794 | ONEM, annual report 2025, full unemployment | `https://rapportannuel.onem.be/accueil/une-evolution-des-allocations/chomage-complet/` | Free reuse with source and date |
| EUR 5,105.5m | NBB / National Accounts Institute, taxes and actual social contributions by type, item D613CS | `https://nsidisseminate-stat.nbb.be/rest/data/BE2,DF_NFGOVTSC_DISS,1.0/all?startPeriod=2024&endPeriod=2026&dimensionAtObservation=AllDimensions` | Free with NBB named; some statistics may have conditions |
| 1,327,994 | INASTI, Chiffres et tendances 2025 | `https://www.inasti.be/sites/rsvz/files/2026-05/Chiffres_et_tendances_2025.pdf` | Free reuse; source and date recommended |
| Declarations by type; split of total tax | IBSA from Statbel, workbook 2.1a, 16 December 2026, sheets 2.1.1.7 and 2.1.4.2 | `https://ibsa.brussels/sites/default/files/documents/2.1a_rev_dep_menages_stat_fisc_declarations_20261216.xlsx` | Free with source named |
| EUR 65,321,680,551 | Statbel, fiscal statistics on income | `https://bestat.statbel.fgov.be/bestat/api/views/520b295c-bf04-4768-a14f-fa58a566ab8c/result/CSV` | Not stated on the page |

**Not checked:** whether the donor can support any of these four within 5%, and whether Chronicle already holds the NBB, INASTI or income-year-2024 figures.

## 10. How the review's findings were handled

| Finding | Where it is fixed |
|---|---|
| P1, parked rows' route to active | gap.md G01, G11, G21; section 9 above |
| P2-2, unemployment spending row | gap.md G22 |
| P2-3, scope field | Step 14 |
| P2-4, two exemption reasons | Step 6 |
| P2-5, missing tests | Section 6. All ten are in, with three more marked "missed by both" and a wider account of what breaks in `test_be_work_income.py` |
| P2-6, bonus counts | Section 5 |
| P2-7, feed repin | Section 3 |
| P2-8, two blocking checks | gap.md, "What any new target must also do"; section 9 above |
| P3-1, generator texts | Steps 3 and 4. `:3442-3443` needs no edit |
| P3-2 | Section 6, with "run it first" |
| P3-3 to P3-5 | gap.md |
