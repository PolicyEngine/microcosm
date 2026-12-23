# Decisions for switching Belgian pay on

ACTIVATION.md gives the steps. REVIEW-FIXES.md corrects them: **where the two differ, the review wins.** This file settles what they leave open. It wins over both.

## Max's decision, d4552

- **Date:** 2026-12-23. **Words:** "yes yes". One reply to two questions asked together, d4552 and d4553, in that order. The first "yes" answers d4552.
- **The question, as put:** may test builds set pay from Belgian social security (RSZ) statistics, treating everyone as working an average year? The Belgium session recommended yes, for test builds only.
- So `words` is "yes yes", `scope` is "BE-MC3", and `note` says that the question was put for test builds only and covered the average year. Don't write "test builds only" as Max's own words.
- It covers the pay map and its annual factor (choices 18 and 21 to 24).

## Max's decision, d4553, not used in this change

- Max said yes the same day: test builds may use US pension records to decide who gets a Belgian state pension and who gets the larger ones, once the number of pensioners has been checked against Belgian counts.
- **Pensions stay parked here.** That check hasn't been done and the step isn't built. Texts that say d4553 is open with Max should now say: "Max decided d4553 on 2026-12-23; the step waits for the check against Belgian counts and for its code."
- If a status label such as `pending_d4553` is what a test or guard reads, keep the label and correct the text beside it. Never relabel a parked row as adopted in this change.

## Decided by the Belgium session

1. **Route B.** ONSS stays parked, because its 2025 figure isn't in the pinned facts yet. Five compared rows go on: holdouts `eurostat_d51a_c1_individual_income_tax` and `fpb_net_mixed_income`; diagnostics `fpb_gross_wages_and_salaries`, `rsz_people_with_pay` and `rsz_pay`. Use the route B column of every count table. ONSS 2025 follows in its own change.
2. **The five other pay sets** aren't in the packaged closed list. Tests swap them in, as section 6 says. Their approvals come with the change that adds the sensitivity runs.
3. **The five compared rows need an independent review** that names each one, before the closed list can hold its sha256. The owner arranges it. Until then leave those five groups out of the list, let the guard's tests fail for that reason alone, and say so in the pull request.
4. **The shared entry-point test** (REVIEW-FIXES.md, finding 1) is being fixed on the branch `scan-json-inside-spec-strings` by someone else. Don't fix it here. Merge main in once that has landed.
5. Nothing here may loosen a check, change a selector, a fact key, a published number or a weight, or let anything be exported.

## The facts file

`be/chronicle_feed.json` pins it. It isn't in the repository. Build it from PolicyEngine/chronicle at the pinned `source_commit`:

    uv run chronicle build-bundle --suite be --out <run>/chronicle-be --slim
    uv run chronicle build-consumer-artifact --facts <run>/chronicle-be --out <run>/artifact

`consumer_facts.jsonl` and `manifest.json` must match the pinned sha256 values. If they don't after an honest try, stop using them: write the generator and test changes, leave the generated files for the owner, and list exactly which commands the owner must run.
