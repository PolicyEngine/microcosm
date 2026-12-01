Every UK register entry that would have lapsed before 15 February 2027 now expires on 15 February 2027, on María's instruction of 1 December 2026, so the registers can be reviewed together in January. No build figure moves: each entry keeps its approver and approval date and stays in force as before.

- **226 entries in eight registers:**
  - 131 calibration measure exclusions, the support floor included;
  - 29 uprating holds;
  - 37 local and 12 national target-fit sign-offs;
  - 11 local binding adjudications;
  - 4 local-area support exclusions;
  - 1 degenerate-surface exclusion and 1 reference-unresolvable measure.
- **Each moved entry records the move:** its adjudication (for an uprating hold, which has none, its reason) ends with "expiry moved to 2027-02-15 on 2026-12-01 by juaristi22 for review in January 2027".
- **Why now:** the local binding adjudication clock had failed the engine-free suite since 1 December, on four DESNZ fences expiring 15 December. The holds and measure-exclusion clocks would have failed from 20 and 25 December.
- **Next:** the expiry clocks fail from 1 February 2027, 14 days before the shared expiry, unless the entries are renewed or retired by then.
- **Retired with it:** the August 2026 confirmation run's three committed evidence files (`uk/national_staging_build_record.json`, `uk/hmrc_income_replay_report.json` and `uk/hmrc_income_release_gate_report.json`, #635) and the test file that only read them. No build, gate or tool reads them; git history keeps them. The record's copy of the degenerate exclusion had become the earliest expiry `tools/run_uk_cut.py`'s preflight scan found, which would have blocked cuts from 11 February 2027.
