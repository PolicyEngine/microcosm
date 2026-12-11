`tools/report_uk_firm_industry_group_counts.py` compares a kept UK firm build's in-frame weighted firm counts by ONS industry group with ONS UK Business 2025 Table 12. It also sets the registered share by group beside HMRC's trader counts by sector. This is tier 2 step T2b, a check in `uk_runtime/firm_industry_group_counts.py` (microcosm#1705); it adds no build option, flag or receipt record. On thinned builds of seeds 42-44:

- Retail (group 47) is 2.02 times the ONS count and health (86-88) 0.15 times.
- The base frame and the company share match ONS by group, so the gap arises in the solve's weights, not in the frame or the legal-status draw.
- The solve meets HMRC's sector rows, summed to each group, to within 0.5%.

The pre-registered gate for moving weights toward ONS group counts while holding traders by sector is shut. Under the pre-registered arithmetic (one allocation, not a solve), the p99 weight ratio is 3.17-3.22, against limits of 2.66-2.70. The default build is unchanged.
