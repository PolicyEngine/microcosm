# Review of the switch-on steps and the gap list

Reviewed files: ACTIVATION.md ("activation", line numbers within a few lines) and a separate gap list ("gap", not included). Checked against PolicyEngine/microcosm origin/main 57dd330f94c21721227756ac6090638a057abd46 and the copy with pull request 2315 applied. No test, build or model was run, so each failing case is traced from code. For finding 1, I ran copies of the test's scanning functions on the package's JSON as data. Short paths are the ones activation.md defines.

**Verdict: request changes. No P0. One P1, three P2, eight P3.** The steps work in the order given, and nearly every count, line and test break is right. The P1 is a test the plan misses: the graph that step 8 writes fails it, and no step fixes it. All eight findings of the earlier review are fixed. Neither file suggests loosening a check or switches pay on.

## P1

### 1. The switched-on graph fails a shared test that the plan never names

- **Where:** activation:225-228 (step 16's run list) and activation:251 onward (section 6). The test is `tests/test_spec_only_country_packages.py:232`, `test__given_country_specs__then_no_python_entrypoints_are_declared`.
- **What it does:** it reads every string in every country file and refuses text shaped like a Python entry point, `dotted.name:word`. Fact keys have that shape. They are allowed only where the key sits in its own named field.
- **Why the switch trips it:** the two comparison nodes carry their rows as one piece of JSON text (`comparison_nodes` in `BUILDER`, `"references": canonical_json(compared).decode()`). The fact keys are then inside a plain string, so the exemption can't apply.
- **Failing case:** step 8 writes `be/transport_graph.json` with `ledger.aggregate_fact.v2:e3c28f2774b8452eeb2acd91` (the income tax holdout) and `ledger.aggregate_fact.v2:c330ad154075a5435a16a63f` (`rsz_pay`) inside `params.references`. The scan finds 0 offenders in today's five files and 2 with the switch on, one per comparison node. Both routes fail, because neither key is the ONSS row's.
- **Why it matters:** step 16 doesn't run this file, so the follower first sees it in CI. It is a guard shared by all countries, so it needs its own reviewed change.
- **Smallest fix:** add the test to section 6 and to step 16's list. Have the scanner parse a string that holds a JSON object or list, then scan the parsed value, so the existing field rule applies. That reads more text and exempts nothing new. I tried it on all 262 country JSON files on main and on both comparison nodes: 0 offenders. Keep a case showing that an entry point hidden in such a string is still refused. This can merge before the switch, beside 2315.

## P2

### 2. Step 5 tells the reader to stop on a correct run

- **Where:** activation:117. "No selector, fact key, number or `selector_sha256` may change. If one does, stop: the artifact isn't the pinned one."
- **Failing case:** the regenerated `be/reference_inventory.json` must change its counts by status (`by_activation_status`, lines 43-110). A careful follower halts there and blames the artifact.
- **Smallest fix:** except those counts, and give the expected ones:

| Rows | Today | Six rows on | Route B |
|---|---|---|---|
| Pre-calibration | 565 active, 5 `requires_wage_map` | 570 active | the same |
| Holdouts | 6 `requires_holdout_measure`, 1 `requires_rules_binding`, 1 `requires_work_income_comparison` | 3 active, 5 `requires_holdout_measure` | 2 active, 5 `requires_holdout_measure`, 1 `requires_rules_binding` |
| Diagnostics | 3 `requires_holdout_measure` | 3 active | the same |

Route A needs the bonus row added in its own state.

### 3. A test in `test_be_work_income.py` breaks and isn't listed

- **Where:** activation:360 onward. The test is `test_income_comparisons_compose_after_calibration`, `tests/test_be_work_income.py:723`.
- **Failing case:** it takes `switch_on` and calls `builder.documents()` itself, so it never uses `merged`. After step 10 that call returns only the graph and the mapping. `_compose` then stops at `:694`, `documents["axiom_rules_bindings"]`, with a KeyError. Neither of the "two changes" at activation:364-365 reaches it.
- **Smallest fix:** add the row. Let `_compose` fill in the packaged bindings, closure and checks when they aren't passed.

### 4. Shared code doesn't refuse the self-employed contributions target

- **Where:** activation:464 and gap:121. Both say that shared code refuses it at `transport/compose.py:3330-3338`.
- **What the code does:** those lines test a stage's declared `outputs` and `derived_outputs` against held-out measures. The rule's output, `belgium_self_employed_selected_annual_social_contribution`, isn't held out. The held-out column, `belgium_self_employed_gross_professional_income`, is the rule's input. An encoder writes it, and an encoder isn't a stage. The other guard, `_holdout_separation_gaps` (`:1156-1209`), compares row measures only.
- **Failing case:** a session adds the target and moves the encoder and rule before calibration, trusting the shared refusal. The build composes. The mixed-income holdout has by then shaped the weights through the contributions fitted to it, and nothing says so.
- **Smallest fix:** say that no shared check catches this, so the session must decide it. Then either make mixed income a diagnostic or add a Belgian guard on the inputs of fitted measures. The statement at gap:105 about the tax measure is right, because that one is a stage's output.

## P3

5. **What the 31,469 covers.** activation:459 calls it "study or training exemptions". ONEM's page says that it also counts people working for a local employment agency and prevention and security agents. The sibling check read ONEM's workbook as 22,105 training, 8,544 study, 817 agency or security work and 3 abroad. A flag built from the text would leave out about 820 payments. Fix: "31,469 with a specific exemption, mostly training and study".
6. **422,050 is a floor.** activation:459 says it answers "at any time in the year", for a narrower group. `targets/unemployment-check/check.md:13-18` found that ONEM puts each person in one scheme only, that of the last month paid. Someone on full unemployment in March and temporary unemployment in November isn't in it. Fix: call it a minimum.
7. **Step 11 describes a loss that doesn't happen.** activation:166 says that `--check` "covers less than before". With pay off, it already compares only the graph and the mapping. Fix: "as today, it covers only the graph and the mapping".
8. **G05 leaves out G03.** gap:144 lists the rows that would close the country level without G03. Section 9 of activation.md says that all four new rows are national, social security included. Fix: add G03.
9. **A refusal test is only half described.** `test_switch_on_needs_the_income_rules` (`tests/test_be_work_income.py:362`) patches `WORK_INCOME`, which step 10 removes, so it stops with an AttributeError. Its message, "no income binding is declared", is in neither list at activation:372. Fix: remove the income bindings from the packaged copy, and keep the message.
10. **"The same statement" isn't quite true.** activation:304, `test_a_runs_pay_rows_carry…`. Its last branch asserts that a row has no `notes`. Rows taken from the package will have them. Fix: say that the helper drops the packaged notes first, or change that branch.
11. **Step 15's search misses text about the deleted file.** activation:222 searches for `d4552` and `raw US dollars`. These still name `tools/be_work_income.json`: `fixtures/be_rulespec_bound_modules.tar.gz.provenance.json` (`selection` and `integrity`, which also say eleven modules), the comment at `tests/test_be_work_income_report.py:435`, and the docstring of `validate_work_income`. Fix: add `-e be_work_income.json`.
12. **Step 4 leaves out two fixed parts of the money text.** The row for `GEN:591-602` says only "Max decided pay". Tests still want the status to start with `session_decision_2026-12-22`, and the description to keep its list of choices (`tests/test_be_money_normalization.py:662-664`, `tests/test_be_money_decisions.py:138-151`). A rewrite that starts with Max's decision fails them. Fix: name both parts.

## The earlier review's findings

| Finding | Result |
|---|---|
| P1, how parked rows become active | Fixed. G01, G11 and G21 describe both routes as the code has them, and the New Zealand trace adds up: 429 + 80 + 101 = 610 |
| P2, unemployment spending row | Fixed, G22. 18 + 18 + 19 + 3 = 58 rows |
| P2, scope field | Fixed. `scope` equals `card_row`, and the limit moves to `note` |
| P2, two exemption reasons | Fixed, step 6 |
| P2, ten missing tests | Fixed, all ten. Findings 1, 3 and 9 are further ones |
| P2, bonus counts | Fixed. All four columns recounted |
| P2, feed repin | Fixed, section 3 |
| P2, two blocking checks | Fixed, gap.md and section 9 |
| P3 | Fixed. Leaving `GEN:3442-3443` alone is right |

## Checked and right

- **Base:** origin/main in the local clone is still 57dd330f94, and the author's working copy matches it plus 2315.
- **Counts:** 45 to 56 nodes, 11 to 14 bindings, 170 to 253 closure entries, 145 to 212 defaults, 15 to 23 barred columns, 109 to 111 mapping rows, 82 to 71 exemptions, 584 to 595 list rows.
- **Step order:** the mapping rows must follow step 8, a second run refuses, and the income file's text breaks no source-citation rule once it is in the package.
- **Fields in step 14:** each matches its row and the list's own rules.
- **Both failed checks:** the switch closes neither, and the code reads as section 9 says. All four proposed rows are needed for the family check.
- **Section 7:** the command's options and source names exist. The EUR 43,733 and 0.1307 are in the session's design (`design-v3.md:537-538`).
- **Published figures, read again on 23 December 2026 on the publisher's own page or file:**

| Figure | Result |
|---|---|
| ONEM 326,794 = 288,077 + 7,248 + 31,469 | Matches. The page calls the 288,077 a monthly average of people and the 31,469 a monthly average of payments |
| NBB D613CS, 2025 | 5,105.5, flagged provisional; 5,322.3 for 2024. The file gives no unit, as activation.md says |
| INASTI, 31 December 2025 | 1,327,994 |
| IBSA from Statbel, income year 2024 | 2,222,427 joint, 4,634,514 individual. A footnote leaves out declarations with zero net taxable income |
| Statbel, income year 2024 | Tax 65,321,680,551 on 6,856,941 declarations, the sum of the two types |
| IBSA split of the tax | 60,902.1 and 4,419.6 million, which add to Statbel's total |

activation:491 can now say that a second reading confirms the ONEM total too.

## Not checked

- No test was run, so section 6 may still miss a break. I read the Belgian test files that the switch can reach, apart from parts of `test_be_transport_graph.py` (1110-1185, 1310-1377, 1409-1700) and `test_be_money_normalization.py` (31-195, 221-320, 350-465, 490-600), and the shared tests that load the Belgian package.
- The ONEM exemption split and the 422,050 rest on the sibling checks' reading. I read the page, not the workbooks or volume 2.
- The FPB and NBB mixed-income figures (EUR 39.83bn and 38.76bn). The first matches the packaged fixture. The second I saw only in `targets/pay-tax/notes.md`.
- Reuse terms for each source, and whether the donor can support any of the four rows.
- The ONSS patch itself, which has its own review.
