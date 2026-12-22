# Signed SOI net income on the pinned US feed

For microcosm#1228, we compared main `471cb670dd0b7746aa1442129185c62276fa8a54`
with #1230 at `b9ea8d9bd71620b15e7b1e8e27704b137dd9dc28`. Both compiled
Chronicle `00151520` for 2024 with the packaged district crosswalk.
The feed SHA-256 was `6742db9372cbe67247a87ef45403380d062f6fee9c6b0206cd635f0eeb67e5b5`.

`tools/compare_us_target_registries.py write` and `compare` produced the
[table](comparison.md) and [JSON](comparison.json) for the aged registry
after Medicaid substitutions. All 27,392 names and values match.

We also compared each pair of serialized target specs field by field in
registry order. Each compile kept all target names and values.

| Compile | Before | After | Specs with changed fields |
|---|---:|---:|---:|
| Unaged | 27,391 | 27,391 | 2,860 |
| Aged | 27,391 | 27,391 | 2,860 |
| Unaged with student loans | 27,521 | 27,521 | 2,860 |
| Aged with student loans | 27,521 | 27,521 | 2,860 |
| Full after substitutions | 27,392 | 27,392 | 2,860 |
| National and state after substitutions | 6,405 | 6,405 | 312 |

Each of the six signed measures accounts for 52 Historic Table 2 targets.
Five have 429 district targets each. Rental and royalty amounts have 403.
Neither Table 1.4 business leg contributes a changed target.

| Field | Historic Table 2 | Congressional district |
|---|---:|---:|
| `hierarchy.category.id` | 312 | 2,548 |
| `hierarchy.category.label` | 312 | 2,548 |
| `hierarchy.target.label` | 312 | 2,548 |
| `metadata.source_variable` | 312 | 2,548 |
| `metadata.variable` | 312 | 2,548 |
| `metadata.soi_source_concept` | 312 | 2,548 |
| `metadata.base_variable` | 208 | 1,690 |
| `metadata.base_variables` | 104 | 832 |

The counts overlap. Schedule C now reads `total_self_employment_income`.
Rental and royalty rows replace the two-variable list with `rental_income`.
Partnership and S corporation rows retain `tax_unit_partnership_s_corp_income`.
Only the Historic Table 2 column applies to the national and state surface.
