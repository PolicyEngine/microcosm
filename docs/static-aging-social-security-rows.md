# Social Security rows without an engine

Two rows check Social Security projection against SSA's published outturn.
`microcosm.build.us_runtime.social_security_rows` computes both from committed
SSA captures (listed in the backcast's `captures.json`, digests checked on
read) and constants whose sources sit beside them. Neither runs an engine or
reads a frame. Neither is a registered test: no tolerance or pass rule is set,
so each reports numbers, not a verdict. The figures below come from running
the module on the committed captures. `test_us_social_security_rows.py` checks
every table below, cells and headings, against the module's output, and pins
the per-age spans and the January-basis extremes stated in the text.

## microcosm#957 against SSA's retired workers

[#957](https://github.com/PolicyEngine/microcosm/pull/957) projected the base
`populace-us-2024-spm-20260909` from 2024 to 2025 in two ways, with
policyengine-us at
[`909176a9`](https://github.com/PolicyEngine/policyengine-us/tree/909176a9402c41a29f8722d7428888febfe2c8af)
(version 2.6.15): the engine's uniform extension, and static aging. Its body
publishes, for 2025, the persons with retirement benefits and their mean
annual benefit under each. `published_run_row()` scores their growth from 2024
against SSA's retired workers.

| 2024 to 2025, retired workers | Count growth | Average growth |
| --- | ---: | ---: |
| Static aging (microcosm#957) | +3.03% | +5.12% |
| Uniform extension (microcosm#957) | +0.93% | +7.32% |
| SSA, December to December | +3.58% | +4.86% |
| SSA, calendar year (two-point approximation) | +3.43% | +4.12% |

Gaps, method minus SSA, in percentage points:

| Method | Count, December | Average, December | Count, calendar | Average, calendar |
| --- | ---: | ---: | ---: | ---: |
| Static aging | -0.54 | +0.26 | -0.39 | +1.00 |
| Uniform extension | -2.65 | +2.46 | -2.50 | +3.19 |

Static aging sits nearer the outturn than the uniform extension on every
column.

**The 2024 base is inferred.** microcosm#957 publishes no 2024 figures (its rows are
2025, 2030 and 2035). Under the uniform
extension at `909176a9`, the weights grow with the population
(`calibration/gov/census/populations/total.yaml`) and each record's retirement
benefit grows with the per-capita Social Security series
(`tools/per_capita_uprating.py`; `social_security_retirement` uprates by the
IRS SOI series, which extends past 2021 by
`calibration/gov/cbo/social_security.yaml`). So the 2024 base divides that
growth out of the uniform 2025 figures:

- count: 52.385 million / (349,806,000 / 346,588,000) = 51.903 million;
- average: $22,967.59 / [(1,575,309 / 1,454,424) / (349,806,000 / 346,588,000)]
  = $21,402.00.

microcosm#957's 2030 and 2035 rows check the inference: under both methods, their
retirement totals equal this 2024 total ($1,110.833 billion) grown by the same
series (2,082,769 and 2,631,845 million dollars in 2030 and 2035) to within
two parts in a billion.

**The SSA side** reads Table 2 of the Monthly Statistical Snapshot: retired
workers in current-payment status (thousands) and their published average
monthly benefit, for December 2023, 2024 and 2025 and November 2024 and 2025.
The calendar basis averages December t-1 and November t, the first and last
benefit months paid in calendar year t, since December's benefits are paid in
January. It approximates the calendar-year mean from two of its twelve months.

Limits:

- Only the count is a forecast. The average follows a total the engine sets.
  Under both methods the weighted retirement total grows from 2024 to 2025
  with CBO's Social Security benefits series in the engine
  (`calibration/gov/cbo/social_security.yaml`, which the IRS SOI series that
  `social_security_retirement` uprates by follows past 2021): 1,575,309 /
  1,454,424 million dollars, +8.31%. It grows through per-capita growth and
  the population under the uniform extension, and through a factor on the
  column under static aging. microcosm#957's published 2025 figures give the same
  total under both, $1,203.160 billion (recipients times mean benefit). That
  growth is not on SSA's calendar basis: the series' 2025 value comes from
  CBO's February 2026 budget projections, likely by fiscal year (inferred),
  and its 2024 value differs from SSA's calendar-year 2024 benefit payments
  (1,471,373 million dollars, Table 4.A3). The 2025 value may include
  retroactive payments under the Social Security Fairness Act (inferred;
  nothing here separates them).
- One year and one component: retired workers, 2024 to 2025.
- The survey counts persons with receipt during a calendar year and their
  annual amounts; SSA counts beneficiaries in current-payment status in a
  month and their monthly benefit. The calendar basis narrows that gap; it
  does not close it.
- microcosm#957 ran an earlier static aging, with a factor for each column. The row
  does not separate static-aging variants or test the annual builder's
  settings.

## G: benefit growth at a fixed age

A retired worker aged a at the end of year y reached 62 in E = y - a + 62.
With relative earnings held fixed, the PIA is proportional to the average wage
index two years before eligibility, AWI(E - 2), because bend points and indexed
earnings both scale with it. COLAs then apply from December E. So the December
benefit at a fixed age grows from year d to year t by

G(a, d to t) = AWI(E_t - 2) / AWI(E_d - 2) x [C(t) / C(E_t - 1)] / [C(d) / C(E_d - 1)],

where C(y) is the cumulative COLA through December y. The claiming factor is
held fixed. `fixed_age_growth_table()` compares G with the growth of SSA's
average monthly benefit for all retired workers at each single age, 62 to 89
(Annual Statistical Supplement Table 5.A1.1, which gives single ages through
89 and age bands above), December
2014 to 2019 and December 2019 to 2024. AWI and COLAs come from SSA's series
pages.

| Age | G, 2014 to 2019 | SSA, 2014 to 2019 | G, 2019 to 2024 | SSA, 2019 to 2024 |
| ---: | ---: | ---: | ---: | ---: |
| 62 | 1.134 | 1.054 | 1.279 | 1.199 |
| 63 | 1.145 | 1.070 | 1.261 | 1.178 |
| 64 | 1.171 | 1.117 | 1.248 | 1.155 |
| 65 | 1.122 | 1.104 | 1.326 | 1.247 |
| 66 | 1.067 | 1.075 | 1.341 | 1.210 |
| 67 | 1.096 | 1.093 | 1.309 | 1.287 |
| 68 | 1.066 | 1.073 | 1.322 | 1.314 |
| 69 | 1.075 | 1.085 | 1.352 | 1.357 |
| 70 | 1.091 | 1.135 | 1.295 | 1.335 |
| 71 | 1.114 | 1.148 | 1.232 | 1.300 |
| 72 | 1.086 | 1.129 | 1.265 | 1.322 |
| 73 | 1.088 | 1.135 | 1.230 | 1.294 |
| 74 | 1.074 | 1.120 | 1.241 | 1.305 |
| 75 | 1.101 | 1.139 | 1.260 | 1.318 |
| 76 | 1.117 | 1.150 | 1.286 | 1.328 |
| 77 | 1.150 | 1.171 | 1.254 | 1.307 |
| 78 | 1.214 | 1.212 | 1.255 | 1.316 |
| 79 | 1.235 | 1.218 | 1.240 | 1.300 |
| 80 | 1.214 | 1.197 | 1.271 | 1.322 |
| 81 | 1.191 | 1.179 | 1.289 | 1.335 |
| 82 | 1.138 | 1.143 | 1.327 | 1.359 |
| 83 | 1.117 | 1.116 | 1.402 | 1.402 |
| 84 | 1.095 | 1.101 | 1.426 | 1.407 |
| 85 | 1.093 | 1.099 | 1.401 | 1.381 |
| 86 | 1.077 | 1.091 | 1.375 | 1.362 |
| 87 | 1.100 | 1.099 | 1.314 | 1.320 |
| 88 | 1.098 | 1.101 | 1.289 | 1.291 |
| 89 | 1.077 | 1.088 | 1.264 | 1.274 |
| COLAs only | 1.069 | | 1.233 | |

By age band, as the mean of log(SSA / G) in log points, and the number of ages
where SSA's growth is nearer G than the COLAs alone:

| Ages | 2014 to 2019: mean gap | Nearer G | 2019 to 2024: mean gap | Nearer G |
| --- | ---: | ---: | ---: | ---: |
| 62 to 66 | -3.9 | 1 of 5 | -7.5 | 0 of 5 |
| 67 to 77 | +2.6 | 10 of 11 | +3.0 | 9 of 11 |
| 78 to 89 | -0.0 | 12 of 12 | +1.4 | 12 of 12 |
| All, mean absolute gap | 2.1 (COLAs only: 5.0) | 23 of 28 | 3.6 (COLAs only: 6.6) | 21 of 28 |

`fixed_age_growth_bands()` computes this table. By single age, in log points
of log(SSA / G):

- From 62 to 65, SSA's averages grow less than G at every age in both periods
  (-7.3 to -1.6 from 2014 to 2019; -7.8 to -6.2 from 2019 to 2024). At 66 the
  sign differs by period: +0.7, then -10.3.
- From 67 to 69, SSA's growth is within 1.8 points of G either way.
- From 70 to 77, SSA's averages grow more than G at every age in both periods
  (+1.9 to +4.3; +3.1 to +5.4).
- From 78 to 89, SSA's growth is within 1.5 points of G at every age from 2014
  to 2019. From 2019 to 2024 it runs 2.4 to 4.7 points above G at 78 to 82 and
  within 1.5 points at 83 to 89, including the peak at 83 to 85 that the COLAs
  alone miss.

Possible causes of the gaps, not separated here (inferred): the full
retirement age rose from 66 toward 67 for workers reaching 62 from 2017, so a
fixed claim age carries a larger reduction; who has claimed by a given age
changes; disabled workers convert to retired workers at full retirement age;
later claiming adds delayed retirement credits at a fixed age; and mortality
differs by lifetime earnings.

On the convention of benefits paid in a calendar year (C(t - 1) and C(d - 1)
in place of C(t) and C(d); `basis="january"`), G from 2019 to 2024 runs from
1.220 (age 73) to 1.414 (age 84) across ages 62 to 90, against 1.2227 for the
COLAs alone.

Limits:

- The claiming factor is held fixed; SSA's averages are not.
- Composition at a fixed age drifts: claim age, mortality and dual
  entitlement.
- Bend-point rounding, the special minimum and earnings after 60 are ignored.
- Whether the December 2024 averages include increases under the Social
  Security Fairness Act is not established here.
- SSA's tables are 100 percent data, so a tolerance for this test would
  cover composition drift, not sampling error. None is set.
- The table reports all retired workers. It does not split by sex.

## Sources

Each is a committed capture; `captures.json` holds its URL (an Internet
Archive capture of the SSA URL where ssa.gov refused scripted requests), the
retrieval date and its sha256.

- SSA, Monthly Statistical Snapshot, Table 2: December 2023, 2024 and 2025;
  November 2024 and 2025.
- SSA, Annual Statistical Supplement, Table 5.A1.1, in the 2015, 2020 and 2025
  editions (December 2014, 2019 and 2024).
- SSA Office of the Chief Actuary, national average wage indexing series,
  1951 to 2025, and cost-of-living adjustments, 1975 to 2026.
- SSA Office of the Chief Actuary, Table 4.A3 (OASDI benefit payments by
  calendar year), the backcast's capture.
- [#957](https://github.com/PolicyEngine/microcosm/pull/957)'s body, for its
  2025 figures and the policyengine-us commit it ran.
