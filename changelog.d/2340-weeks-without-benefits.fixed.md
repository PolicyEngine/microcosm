The US base keeps weeks looking for work on the PUF tax-detail half for people without unemployment benefits (microcosm#2340).

- The `weeks_unemployed_input` stage no longer sets that half's drawn weeks to zero where `unemployment_compensation` is zero, a rule carried over from the retired pipeline. Benefits still predict the weeks, and the clip to 0-52 and the rounding stay.
- `us_weeks_unemployed_signal` no longer requires benefits for weeks on that half, and grades it against the survey half's bands: 1.5% to 10% of people with weeks (was 0.1% to 3%), and 0.2 to 2.0 mean weeks per person (was 0.01 to 0.5). A half with weeks only for people with benefits now fails.
- Census rows keep the rule in the pool's calibration and in the ACS local lane, and keep their bands, now under their own name, `acs`.
